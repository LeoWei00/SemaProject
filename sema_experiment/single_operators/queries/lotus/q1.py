import lotus
import pandas as pd
from lotus.models import LM

if __name__ == "__main__":
    # Load the dataset
    df = pd.read_parquet("../../../../data/bird_datasets_parquet/social_media/twitter.parquet")
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1")

    lotus.settings.configure(lm=lm)
    # Get subset of data
    test_df = df[:32678]

    # Apply semantic filter
    user_instruction = ('The sentiment label rules are:\n'
                        '- sentiment > 0 -> Positive\n'
                        '- sentiment = 0 -> Neutral\n'
                        '- sentiment < 0 -> Negative.\n'
                        'Task: Judge whether the {Sentiment} is consistent with the {text} content.')

    filtered_df = test_df.sem_filter(user_instruction, default=False)
    filtered_df['TweetID'].to_csv('q1_result.csv', index=False, header=['id'])