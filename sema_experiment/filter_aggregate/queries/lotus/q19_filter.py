import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    # Load the dataset
    paper_df = pd.read_parquet("../../../../data/bird_datasets_parquet/authors/Paper.parquet")
    journal_df = pd.read_parquet("../../../../data/bird_datasets_parquet/authors/Journal.parquet")
    lm = LM(model="hosted_vllm/gemma-3-12b-it", temperature=0.0, api_base="http://localhost:8000/v1/")

    lotus.settings.configure(lm=lm)

    journal_df = journal_df[journal_df['ShortName'].isin(['TODS', 'VLDB', 'TKDE', 'JDM', 'DKE'])]
    paper_df = paper_df[paper_df['Year'].between(2000, 2011)]
    paper_df = pd.merge(paper_df, journal_df, left_on='JournalId', right_on='Id', how='inner')
    paper_df = paper_df[paper_df['Keyword'].notnull()]

    # Apply semantic filter
    filter_instruction = 'Based on the keywords {Keyword}, determine if this paper is related to database systems, data management, or query processing)'
    filtered_df = paper_df.sem_filter(filter_instruction, default=False)
    filtered_df['Id_x'].to_csv('q19_filter_result.csv', index=False, header=['id'])