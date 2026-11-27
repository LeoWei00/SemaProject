import lotus
import pandas as pd
from lotus.models import LM
import time

if __name__ == "__main__":
    df = pd.read_csv("q5_lotus.csv")
    lm = LM(model="hosted_vllm/gemma-3-4b-it", temperature=0.0, api_base="http://localhost:8000/v1")
    lotus.settings.configure(lm=lm)

    # Get subset of data
    user_instruction = ('The fine of more serious food safety problems will be higher.\n'
                        'The fine label rules are:\n'
                        '- fine = 100 -> Minor\n'
                        '- fine = 250 -> Serious\n'
                        '- fine = 500 -> Critical\n'
                        'Fine example:\n'
                        '1. {{inspector_comment}}: REPAIR THE DRAIN STOPPER FOR THE RIGHT COMPARTMENT OF THE 3 COMPARTMENT SINK SO THAT IT CAN BE USED TO HOLD WATER. {{fine}}: 100\n'
                        '2. {{inspector_comment}}: NO CHEMICAL TEST STRIPS ON PREMISES-MUST PROVIDE. SERIOUS VIOLATION 7-38-030. {{fine}}: 250\n'
                        '3. {{inspector_comment}}: FOUND WALK IN COOLER TEMPERATURE AT 45.3F. CRITICAL VIOLATION.7-38-005( A)  {{fine}}: 500\n'
                        'Task: Determine the {inspector_comment} is consistent with the {fine}. Output true or false only')

    filtered_df = df.sem_filter(user_instruction, default=False)
    filtered_df['inspection_id'].to_csv('q5_result.csv', index=False, header=['inspection_id'])
