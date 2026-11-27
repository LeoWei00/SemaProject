import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    # Load the dataset
    df = pd.read_parquet("../../../../data/bird_datasets_parquet/chicago_crime/IUCR.parquet")
    lm = LM(model="hosted_vllm/gemma-3-4b-it", temperature=0.0, api_base="http://localhost:8000/v1")

    lotus.settings.configure(lm=lm)
    # Get subset of data
    user_instruction = ('The index_code label rules are:\n'
                        '- index_code = I -> Indexed (severe, such as murder, rape, arson, and robbery)\n'
                        '- index_code = N -> Non-Indexed (less serve, such as vandalism, weapons violations, and peace disturbance)\n'
                        'Task: Determine whether the crime''s {primary_description} and {secondary_description} indicates this crime is consisted with {index_code}')

    filtered_df = df.sem_filter(user_instruction, default=False)
    filtered_df['iucr_no'].to_csv('q3_result.csv', index=False, header=['iucr_no'])
