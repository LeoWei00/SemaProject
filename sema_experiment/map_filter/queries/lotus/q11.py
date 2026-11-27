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
    target_coins = coins_df[coins_df['status'].isin(['untracked', 'inactive'])]
    target_coins = target_coins[target_coins['description'].notnull()]
    target_historical = historical_df[historical_df['date'] == '2019-01-09']
    
    # Step 2: Filter movie_genres to get movies with target genres
    target_coins = pd.merge(target_coins, target_historical, left_on='id', right_on='coin_id', how='inner')
    
    # Step 3: Apply semantic map and semantic filters
    filter_instruction = '{_map} indicates cryptocurrency is under development or in testnet.'
    map_instruction = 'According to {description},introduce the situation of cryptocurrency circulation'
    
    # Apply semantic filters using lotus
    map_df = target_coins.sem_map(map_instruction)
    filtered_df = map_df.sem_filter(filter_instruction, default=False)
    
    # Save results
    filtered_df[['id']].to_csv('q11_result.csv', index=False, header=['coin_id'])
    