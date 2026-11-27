import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    # Load the datasets
    coins_df = pd.read_parquet("../../../../data/bird_datasets_parquet/coinmarketcap/coins.parquet")
    historical_df = pd.read_parquet("../../../../data/bird_datasets_parquet/coinmarketcap/historical.parquet")
    
    # Configure LM
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1")
    lotus.settings.configure(lm=lm)
    
    # Step 1: Filter genres to get target genre IDs
    target_coins = coins_df[coins_df['platform_id'].isnull() & coins_df['description'].notnull()]
    target_historical = historical_df[(historical_df['date'] == '2019-01-10') & (historical_df['circulating_supply'].notnull()) & (historical_df['total_supply'].notnull())]
    
    # Step 2: Filter movie_genres to get movies with target genres
    target_coins = pd.merge(target_coins, target_historical, left_on='id', right_on='coin_id', how='inner')
    
    # Step 3: Apply semantic map and semantic filters
    filter_instruction = 'Based on the technological characteristics {_map}, determine whether cryptocurrency has its own independent blockchain or consensus mechanism'
    map_instruction = 'From the description {description}, extract information about the underlying technology of cryptocurrency, focusing on whether it mentions a proprietary blockchain, a native consensus mechanism, or an independent network. Provide a concise summary of these technological characteristics.'
    
    # Apply semantic filters using lotus
    map_df = target_coins.sem_map(map_instruction)
    filtered_df = map_df.sem_filter(filter_instruction, default=False)
    
    # Save results
    filtered_df[['id']].to_csv('q12_result.csv', index=False, header=['coin_id'])
    