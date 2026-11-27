import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    start_time = time.time()
    # Load the dataset
    df = pd.read_parquet("../../../../data/bird_datasets_parquet/app_store/user_reviews.parquet")
    playstore = pd.read_parquet("../../../../data/bird_datasets_parquet/app_store/playstore.parquet")
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1")

    lotus.settings.configure(lm=lm)

    playstore = playstore[playstore['Rating'] >= 4.5]
    df = pd.merge(df, playstore, on='App', how='inner')
    df = df[df['Sentiment_Subjectivity'].notnull()]
    df = df[df['Translated_Review'] != 'nan']
    df = df[df['Translated_Review'].str.len() < 255]
    df = df[df['Sentiment_Polarity'].astype(float) > 0.3]

    # Apply semantic filter
    user_instruction1 = '{Translated_Review} is a valid user review (which is a complete sentence and has informative content)'
    user_instruction2 = '{Translated_Review} is a positive user review'
    user_instruction3 = '{Translated_Review} shows that this app is easy to use and has a good user experience'

    filtered_df = df.sem_filter(user_instruction1, default=False)
    filtered_df = filtered_df.sem_filter(user_instruction2, default=False)
    filtered_df = filtered_df.sem_filter(user_instruction3, default=False)

    filtered_df['id'].to_csv('q7_result.csv', index=False, header=['user_review_id'])
    end_time = time.time()