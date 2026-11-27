import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    # Load the dataset
    twitter_df = pd.read_parquet("../../../../data/bird_datasets_parquet/social_media/twitter.parquet")
    user_df = pd.read_parquet("../../../../data/bird_datasets_parquet/social_media/user.parquet")
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1/")

    lotus.settings.configure(lm=lm)

    user_df = user_df[user_df['Gender'] == 'Female']
    twitter_df = pd.merge(twitter_df, user_df, on='UserID', how='inner')
    twitter_df = twitter_df[twitter_df['Sentiment'] == 0.0]
    twitter_df = twitter_df[twitter_df['TweetID'].notnull()]
    twitter_df = twitter_df[twitter_df['Klout'] > 50]

    # Apply semantic filter
    filter_instruction = 'Tweets with content as {text} are about job postings, recruitment announcements, hiring notices, or career opportunities related to AWS or cloud computing (looking for phrases like hiring, job opening, career opportunity, we are looking for, join our team, etc.)'
    map_instruction = 'From the job posting tweet {text}, extract the specific job titles and required skills mentioned.\nReturn them as a comma-separated list (e.g., Software Engineer, Python, AWS, Machine Learning).\nFocus on concrete job titles and technical skills'

    print(f"Number of tweets: {len(twitter_df)}")
    filtered_df = twitter_df.sem_filter(filter_instruction, default=False)

    mapped_df = filtered_df.sem_map(map_instruction)
    print(f"Number of filtered tweets: {len(filtered_df)}")
    print(f"Number of mapped tweets: {len(mapped_df)}")
    mapped_df[['TweetID', '_map']].to_csv('q16_result.csv', index=False, header=['tweet_id', 'info'])