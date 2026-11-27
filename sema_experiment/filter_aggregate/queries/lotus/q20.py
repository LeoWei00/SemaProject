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
    
    # Check if we have any filtered data
    if len(filtered_df) == 0:
        print("Warning: No data passed the semantic filter")
        # Create empty result
        empty_df = pd.DataFrame(columns=['ConferenceId', 'output'])
        empty_df.to_csv('q20_result.csv', index=False, header=['trends'])
    else:
        # Apply HAVING COUNT(*) > 3 filter before aggregation
        # Count the number of papers per ConferenceId in the filtered data
        conference_counts = filtered_df.groupby('ConferenceId').size()
        # Filter conferences with more than 3 papers
        valid_conferences = conference_counts[conference_counts > 3].index
        
        if len(valid_conferences) == 0:
            print("Warning: No conferences have more than 3 papers after filtering")
            # Create empty result
            empty_df = pd.DataFrame(columns=['ConferenceId', 'output'])
            empty_df.to_csv('q20_result.csv', index=False, header=['trends'])
        else:
            # Filter the data to only include valid conferences
            filtered_df = filtered_df[filtered_df['ConferenceId'].isin(valid_conferences)]
            
            # Now perform semantic aggregation
            agg_df = filtered_df.sem_agg(agg_instruction, group_by='ConferenceId', suffix="output")
            
            agg_df[['ConferenceId', 'output']].to_csv('q20_result.csv', index=False, header=['conference_id', 'trends'])