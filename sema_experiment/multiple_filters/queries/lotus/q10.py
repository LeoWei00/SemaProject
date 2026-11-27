import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    # Load the datasets
    movie_df = pd.read_parquet("../../../../data/bird_datasets_parquet/movies_4/movie.parquet")
    movie_genres_df = pd.read_parquet("../../../../data/bird_datasets_parquet/movies_4/movie_genres.parquet")
    genre_df = pd.read_parquet("../../../../data/bird_datasets_parquet/movies_4/genre.parquet")
    
    # Configure LM
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1")
    lotus.settings.configure(lm=lm)
    
    # Filter movie_genres to get movies with target genres
    target_movie_ids = pd.merge(movie_genres_df, genre_df, on='genre_id', how='inner')
    movie_df = movie_df[movie_df['movie_id'].isin(target_movie_ids['movie_id'])]
    
    # Filter movies based on basic conditions
    filtered_movies = movie_df[
        (movie_df['overview'].str.len() < 255) &
        (movie_df['overview'].notnull()) &
        (movie_df['movie_status'] == 'Released')
    ].copy()
    
    # Step 4: Apply semantic filters
    user_instruction1 = 'The {overview} shows that the movie is set in the past'
    user_instruction2 = 'The {overview} shows that the movie focuses on a central role'
    user_instruction3 = 'The {overview} shows that the movie is based on historical events or a folk story'
    
    # Apply semantic filters using lotus
    filtered_df = filtered_movies.sem_filter(user_instruction1, default=False)
    filtered_df = filtered_df.sem_filter(user_instruction2, default=False)
    filtered_df = filtered_df.sem_filter(user_instruction3, default=False)
    
    # Save results
    filtered_df[['movie_id']].to_csv('q10_result.csv', index=False, header=['movie_id'])