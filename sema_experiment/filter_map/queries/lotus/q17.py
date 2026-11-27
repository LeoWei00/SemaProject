import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    # Load the dataset
    twitter_df = pd.read_parquet("../../../../data/bird_datasets_parquet/social_media/twitter.parquet")
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1/")

    lotus.settings.configure(lm=lm)

    twitter_df = twitter_df[twitter_df['Sentiment'] < -2.5]
    twitter_df = twitter_df[twitter_df['Klout'] > 20]
    twitter_df = twitter_df[twitter_df['TweetID'].notnull()]

    # Apply semantic filter
    filter_instruction = 'Tweets with content as {text} discuss security concerns, privacy issues, data protection, cybersecurity threats, authentication problems, or confidentiality matters related to AWS services'
    map_instruction = 'Based on the tweet content :"{text}", identify the main type of security or privacy concern being expressed.\nClassify it into one of the categories like [data breach, unauthorized access, encryption weakness, compliance violation, identity theft, service vulnerability, configuration error, monitoring concerns, other].\nOutput only the category that best fits the tweet, without any other text or reasoning.'

    filtered_df = twitter_df.sem_filter(filter_instruction, default=False)
    mapped_df = filtered_df.sem_map(map_instruction)

    mapped_df[['TweetID', '_map']].to_csv('q17_result.csv', index=False, header=['tweet_id', 'type'])