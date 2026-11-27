import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    start_time = time.time()
    # Load the dataset
    df = pd.read_parquet("../../../../data/bird_datasets_parquet/food_inspection/violations.parquet")
    lm = LM(model="hosted_vllm/gemma-3-4b-it", temperature=0.0, api_base="http://localhost:8000/v1")

    lotus.settings.configure(lm=lm)
    # Get subset of data
    user_instruction = ('Task: Classify the given violation {description} into exactly one of these categories:\n'
                        '- Low Risk\n'
                        '- Moderate Risk\n'
                        '- High Risk\n'
                        'Example:\n'
                        '{{Input}}: Inadequate and inaccessible handwashing facilities {{Output}}: Moderate Risk\n'
                        '{{Input}}: Unclean or degraded floors walls or ceilings {{Output}}: Low Risk\n'
                        '{{Input}}: Unclean or unsanitary food contact surfaces {{Output}}: High Risk'
                        'Output only the risk category, with no explanations, no quotes, and no extra words.')

    df = df.sem_map(user_instruction)
    df['_map'].to_csv('q4_result.csv', index=False, header=['predicted_category'])

