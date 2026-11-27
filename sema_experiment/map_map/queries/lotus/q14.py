import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    # Load the dataset
    movie_df = pd.read_parquet("../../../../data/bird_datasets_parquet/movies_4/movie.parquet")
    movie_languages_df = pd.read_parquet("../../../../data/bird_datasets_parquet/movies_4/movie_languages.parquet")
    language_df = pd.read_parquet("../../../../data/bird_datasets_parquet/movies_4/language.parquet")
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1/")

    lotus.settings.configure(lm=lm)

    movie_languages_df = pd.merge(movie_languages_df, language_df, on='language_id', how='inner')
    movie_df = movie_df[movie_df['movie_id'].isin(movie_languages_df[movie_languages_df['language_name'] == 'English']['movie_id'])]
    movie_df = movie_df[movie_df['movie_status'] == 'Released']
    movie_df = movie_df[movie_df['popularity'] > 10]
    movie_df = movie_df[movie_df['overview'].str.len() < 255]
    movie_df = movie_df[movie_df['overview'].str.len() > 0]

    user_instruction1 = 'Summarize the main plot of {overview}'
    user_instruction2 = 'Classify {_map} into one of the following categories:\n[Sci-Fi, Crime, Thriller, Romance, Drama, Horror, Comedy, War, Fantasy, Family, Animation, Biography, Other]\nOutput only the category that best fits the movie, without any other text or reasoning content.'

    mapped_df = movie_df.sem_map(user_instruction1)
    mapped1_df = mapped_df.sem_map(user_instruction2)

    mapped1_df[['movie_id', '_map']].to_csv('q14_result.csv', index=False, header=['movie_id', 'category'])