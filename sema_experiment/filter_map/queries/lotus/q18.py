import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    # Load the dataset
    twitter_df = pd.read_parquet("../../../../data/bird_datasets_parquet/social_media/twitter.parquet")
    location_df = pd.read_parquet("../../../../data/bird_datasets_parquet/social_media/location.parquet")
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1/")

    lotus.settings.configure(lm=lm)

    twitter_df = twitter_df[twitter_df['Sentiment'] >= 3.0]
    twitter_df = twitter_df[twitter_df['Reach'] > 1000]
    location_df = location_df[location_df['Country'].isin(['United States', 'Canada', 'United Kingdom'])]
    twitter_df = pd.merge(twitter_df, location_df, on='LocationID', how='inner')
    twitter_df = twitter_df[twitter_df['TweetID'].notnull()]

    # Apply semantic filter
    filter_instruction = 'Tweet with content as {text} mentions amazon web services or cloud services, including specific AWS products or general cloud computing issues'
    map_instruction = 'From this tweet "{text}", extract the main topic or subject being discussed about programming or development.\n Return the matching category in one of the following categories: [performance optimization, learning resources, job opportunities, technical issues, new features, other].\n Output only the category that best fits the tweet, without any other text or reasoning.'
    filtered_df = twitter_df.sem_filter(filter_instruction, default=False)
    mapped_df = filtered_df.sem_map(map_instruction)

    mapped_df[['TweetID', '_map']].to_csv('q18_result.csv', index=False, header=['tweet_id', 'info'])