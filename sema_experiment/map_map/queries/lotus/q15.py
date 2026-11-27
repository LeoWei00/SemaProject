import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    # Load the dataset
    movie_df = pd.read_parquet("../../../../data/bird_datasets_parquet/movies_4/movie.parquet")
    production_country_df = pd.read_parquet("../../../../data/bird_datasets_parquet/movies_4/production_country.parquet")
    country_df = pd.read_parquet("../../../../data/bird_datasets_parquet/movies_4/country.parquet")
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1/")

    lotus.settings.configure(lm=lm)
    
    production_country_df = pd.merge(production_country_df, country_df, on='country_id', how='inner')
    production_country_df = production_country_df[production_country_df['country_iso_code'] == 'US']
    movie_df = movie_df[movie_df['movie_id'].isin(production_country_df['movie_id'])]
    movie_df = movie_df[movie_df['vote_average'] > 6.0]
    movie_df = movie_df[movie_df['release_date'].between('2000-01-01', '2015-12-31')]
    movie_df = movie_df[movie_df['overview'].str.len() < 255]

    # Apply semantic filter
    user_instruction1 = 'Extract all conflicts from movie {overview} as one sentence.'
    user_instruction2 = ('This is a multi-label classification task. Given the conflicts {_map},'
                         'identify what the main character is in conflict with, and classify the it in the format "character vs X", '
                         'where X is one or more of: [Character, Self, Society, Nature, Technology, Machine, Supernatural, Fate, Other].\n'
                         'Output only X, as a comma-separated list (e.g., Self, Society).\n'
                         'Do not include explanations or reasoning.')

    mapped_df = movie_df.sem_map(user_instruction1)
    mapped1_df = mapped_df.sem_map(user_instruction2)

    mapped1_df[['movie_id', '_map']].to_csv('q15_result.csv', index=False, header=['movie_id', 'categories'])