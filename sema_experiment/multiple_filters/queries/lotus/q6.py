import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    start_time = time.time()
    # Load the dataset
    df = pd.read_parquet("../../../../data/bird_datasets_parquet/coinmarketcap/coins.parquet")
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1/")

    lotus.settings.configure(lm=lm)

    df = df[df['category'] == 'coin']
    df = df[df['description'].notnull()]

    # Apply semantic filter
    user_instruction1 = 'The {description} shows that this cryptocurrency has a big supply amount.'
    user_instruction2 = 'The {description} indicates that this cryptocurrency is still in circulation.'
    user_instruction3 = 'It can be inferred from the {description} that the price of this cryptocurrency is rising.'

    filtered_df = df.sem_filter(user_instruction1, default=False)
    filtered_df = filtered_df.sem_filter(user_instruction2, default=False)
    filtered_df = filtered_df.sem_filter(user_instruction3, default=False)

    filtered_df['id'].to_csv('q6_result.csv', index=False, header=['coin_id'])
    end_time = time.time()