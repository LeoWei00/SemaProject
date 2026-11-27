import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    # Load the dataset
    df = pd.read_parquet("../../../../data/bird_datasets_parquet/superstore/product.parquet")
    lm = LM(model="hosted_vllm/gemma-3-4b-it", temperature=0.0, api_base="http://localhost:8000/v1")

    lotus.settings.configure(lm=lm)
    # Get subset of data
    user_instruction = ('Classify the given {Product Name} into exactly one of these categories:\n'
                        '[Furniture, Office Supplies, Technology].\n'
                        'Output only the category name, with no explanations, no quotes, and no extra words.\n'
                        'Example:\n'
                        'Input1: Hon Metal Bookcases, Black Output1: Furniture\n'
                        'Input2: AT&T CL2909 Output2: Technology\n'
                        'Input3: Belkin F9S820V06 8 Outlet Surge Output: Office Supplies')

    df = df.sem_map(user_instruction)
    df['_map'].to_csv('q2_result.csv', index=False, header=['predicted_category'])
