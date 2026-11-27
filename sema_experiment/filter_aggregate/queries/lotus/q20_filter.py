import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    # Load the dataset
    paper_df = pd.read_parquet("../../../../data/bird_datasets_parquet/authors/Paper.parquet")
    conference_df = pd.read_parquet("../../../../data/bird_datasets_parquet/authors/Conference.parquet")
    paper_author_df = pd.read_parquet("../../../../data/bird_datasets_parquet/authors/PaperAuthor.parquet")
    author_df = pd.read_parquet("../../../../data/bird_datasets_parquet/authors/Author.parquet")
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1/")

    lotus.settings.configure(lm=lm)

    paper_df = pd.merge(paper_df, conference_df, left_on='ConferenceId', right_on='Id', how='inner')
    paper_author_df = pd.merge(paper_author_df, author_df, left_on='AuthorId', right_on='Id', how='inner')
    paper_author_df = paper_author_df[paper_author_df['Affiliation_y'].str.contains('institute|laboratory|research center', case=False, na=False)]
    paper_df = paper_df[paper_df['Id_x'].isin(paper_author_df['PaperId'])]
    paper_df = paper_df[paper_df['Keyword'].notnull()]
    paper_df = paper_df[paper_df['Keyword'].str.len() > 0]

    # Apply semantic filter
    filter_instruction = 'Determine whether the paper with keyword as {Keyword} is related to interdisciplinary methods.'
    agg_instruction = 'Identify and summarize the major interdisciplinary research trends from the following keywords: {Keyword}. Return only one sentence.'

    filtered_df = paper_df.sem_filter(filter_instruction, default=False)
    filtered_df['Id_x'].to_csv('q20_filter_result.csv', index=False, header=['id'])
