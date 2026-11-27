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
    
    # Step 1: Filter genres to get target genre IDs
    target_genres = ['Thriller', 'Comedy', 'Western']
    genre_df = genre_df[genre_df['genre_name'].isin(target_genres)]
    movie_genres_df = pd.merge(movie_genres_df, genre_df, on='genre_id', how='inner')

    # Step 2: Filter movie_genres to get movies with target genres
    target_movies = movie_df[(movie_df['movie_id'].isin(movie_genres_df['movie_id'])) & (movie_df['revenue'] > movie_df['budget']) & (movie_df['overview'].str.len() < 255)]
    
    # Step 3: Apply semantic map and semantic filters
    filter_instruction = '{_map} indicates the story is set in modern times rather than historical periods.'
    map_instruction = 'Summarize the geographic and temporal background of the movie according to {overview}.'
    
    # Apply semantic filters using lotus
    map_df = target_movies.sem_map(map_instruction)
    filtered_df = map_df.sem_filter(filter_instruction, default=False)
    
    # Save results
    filtered_df[['movie_id']].to_csv('q13_result.csv', index=False, header=['movie_id'])
    