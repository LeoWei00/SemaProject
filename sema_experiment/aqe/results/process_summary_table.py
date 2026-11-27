#!/usr/bin/env python3
"""
Process query summary table to format numbers and filter duplicate entries.
"""

import pandas as pd
import numpy as np

def process_summary_table(input_file, output_file):
    """Process the summary table with formatting and deduplication."""
    print(f"Processing {input_file}...")
    
    # Read the CSV file
    df = pd.read_csv(input_file)
    
    # Convert accuracy metrics to percentage and format to 2 decimal places
    accuracy_metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
    for metric in accuracy_metrics:
        df[metric] = (df[metric] * 100).round(2)
    
    # Format latency columns to 2 decimal places
    latency_columns = [
        'Total_Latency', 'Exploration_Latency', 'Exploitation_Latency',
        'Expression_Exploration_Latency', 'Path_Exploration_Latency'
    ]
    
    for col in latency_columns:
        df[col] = df[col].round(2)
    
    # Format small latency columns to keep 2 significant digits after decimal point
    def format_small_latency(value):
        if value == 0:
            return 0.0
        # Convert to string to find significant digits
        value_str = f"{value:.10f}"
        # Remove leading zeros after decimal point
        if '.' in value_str:
            decimal_part = value_str.split('.')[1]
            # Find first non-zero digit
            first_non_zero = 0
            for i, digit in enumerate(decimal_part):
                if digit != '0':
                    first_non_zero = i
                    break
            # Keep first 2 significant digits after decimal point
            significant_digits = decimal_part[first_non_zero:first_non_zero+2]
            if significant_digits:
                return float(f"0.{'0' * first_non_zero}{significant_digits}")
        return value
    
    df['Optimizer_Latency'] = df['Optimizer_Latency'].apply(format_small_latency)
    df['Planner_Latency'] = df['Planner_Latency'].apply(format_small_latency)
    
    # Format cost to keep first 3 significant digits after decimal point
    def format_cost(cost):
        if cost == 0:
            return 0.0
        # Convert to string to find significant digits
        cost_str = f"{cost:.10f}"
        # Remove leading zeros after decimal point
        if '.' in cost_str:
            decimal_part = cost_str.split('.')[1]
            # Find first non-zero digit
            first_non_zero = 0
            for i, digit in enumerate(decimal_part):
                if digit != '0':
                    first_non_zero = i
                    break
            # Keep first 3 significant digits after decimal point
            significant_digits = decimal_part[first_non_zero:first_non_zero+3]
            if significant_digits:
                return float(f"0.{'0' * first_non_zero}{significant_digits}")
        return cost
    
    df['Cost'] = df['Cost'].apply(format_cost)
    
    # Format token columns to integers
    token_columns = [
        'Input_Tokens', 'Output_Tokens', 'Exploitation_Input_Tokens',
        'Exploitation_Output_Tokens'
    ]
    
    for col in token_columns:
        if col in df.columns:
            df[col] = df[col].astype(int)
    
    # Calculate cost columns
    def calculate_cost(input_tokens, output_tokens):
        """Calculate cost using formula: (0.04*input_tokens + 0.13*output_tokens) / 1e6"""
        return (0.04 * input_tokens + 0.13 * output_tokens) / 1e6
    
    # Calculate Expression Exploration Cost
    df['Expression_Exploration_Cost'] = df.apply(
        lambda row: calculate_cost(
            row['Expression_Exploration_Input_Tokens'], 
            row['Expression_Exploration_Output_Tokens']
        ), axis=1
    )
    
    # Calculate Path Exploration Cost
    df['Path_Exploration_Cost'] = df.apply(
        lambda row: calculate_cost(
            row['Path_Exploration_Input_Tokens'], 
            row['Path_Exploration_Output_Tokens']
        ), axis=1
    )
    
    # Calculate All Exploration Cost (sum of expression and path exploration costs)
    df['All_Exploration_Cost'] = df['Expression_Exploration_Cost'] + df['Path_Exploration_Cost']
    
    # Format cost columns to keep first 3 significant digits after decimal point
    def format_cost_3_digits(cost):
        if cost == 0:
            return 0.0
        # Convert to string to find significant digits
        cost_str = f"{cost:.10f}"
        # Remove leading zeros after decimal point
        if '.' in cost_str:
            decimal_part = cost_str.split('.')[1]
            # Find first non-zero digit
            first_non_zero = 0
            for i, digit in enumerate(decimal_part):
                if digit != '0':
                    first_non_zero = i
                    break
            # Keep first 3 significant digits after decimal point
            significant_digits = decimal_part[first_non_zero:first_non_zero+3]
            if significant_digits:
                return float(f"0.{'0' * first_non_zero}{significant_digits}")
        return cost
    
    df['Expression_Exploration_Cost'] = df['Expression_Exploration_Cost'].apply(format_cost_3_digits)
    df['Path_Exploration_Cost'] = df['Path_Exploration_Cost'].apply(format_cost_3_digits)
    df['All_Exploration_Cost'] = df['All_Exploration_Cost'].apply(format_cost_3_digits)
    
    # Format Best_Path_Index to integer
    df['Best_Path_Index'] = df['Best_Path_Index'].astype(int)
    
    # Create a function to extract accuracy threshold as float for comparison
    def extract_acc_threshold(acc_str):
        if acc_str == 'N/A':
            return 0.0
        try:
            return float(acc_str.replace('accuracy_', ''))
        except:
            return 0.0
    
    # Add a column for sorting by accuracy threshold
    df['acc_threshold_num'] = df['Acc_Threshold'].apply(extract_acc_threshold)
    
    # Group by Query, Strategy, and Best_Path_Index, then keep the row with highest accuracy threshold
    # Also keep accuracy_1 cases if they exist
    print("Filtering duplicate entries...")
    
    # First, identify accuracy_1 cases
    accuracy_1_cases = df[df['Acc_Threshold'] == 'accuracy_1'].copy()
    
    # For non-accuracy_1 cases, sort by accuracy threshold descending to keep the highest one
    non_accuracy_1_cases = df[df['Acc_Threshold'] != 'accuracy_1'].copy()
    df_sorted = non_accuracy_1_cases.sort_values(['Query', 'Strategy', 'Best_Path_Index', 'acc_threshold_num'], 
                                                ascending=[True, True, True, False])
    
    # Drop duplicates for non-accuracy_1 cases, keeping the first (highest accuracy threshold)
    df_filtered_non_1 = df_sorted.drop_duplicates(subset=['Query', 'Strategy', 'Best_Path_Index'], 
                                                keep='first')
    
    # Combine accuracy_1 cases with filtered non-accuracy_1 cases
    df_filtered = pd.concat([df_filtered_non_1, accuracy_1_cases], ignore_index=True)
    
    # Remove the temporary column
    df_filtered = df_filtered.drop('acc_threshold_num', axis=1)
    
    # Define custom query order
    query_order = ['q6', 'q7', 'q8', 'q9', 'q10']
    df_final = df_filtered.copy()
    df_final['Query'] = pd.Categorical(df_final['Query'], categories=query_order, ordered=True)
    
    # Sort the final result
    df_final = df_final.sort_values(['Query', 'Strategy', 'Best_Path_Index'])
    
    # Save the processed table
    df_final.to_csv(output_file, index=False)
    print(f"Saved processed table to {output_file}")
    
    # Create a formatted text version
    text_file = output_file.replace('.csv', '.txt')
    create_formatted_text(df_final, text_file)
    
    return df_final

def create_formatted_text(df, text_file):
    """Create a formatted text version of the summary table."""
    print(f"Creating formatted text version: {text_file}")
    
    with open(text_file, 'w') as f:
        f.write("Processed Query Summary Table\n")
        f.write("=" * 120 + "\n\n")
        
        # Define custom query order for text output
        query_order = ['q6', 'q7', 'q8', 'q9', 'q10']
        unique_queries = [q for q in query_order if q in df['Query'].unique()]
        
        # Group by query in custom order
        for query in unique_queries:
            f.write(f"Query: {query}\n")
            f.write("-" * 60 + "\n")
            
            # Header
            f.write(f"{'Config':<25} {'Strategy':<12} {'Best_Path':<8} {'Total_Lat':<10} "
                   f"{'Acc(%)':<8} {'Prec(%)':<8} {'Rec(%)':<8} {'F1(%)':<8} "
                   f"{'In_Tok':<8} {'Out_Tok':<8} {'Exploit_In':<8} {'Exploit_Out':<8} "
                   f"{'Expr_Cost':<10} {'Path_Cost':<10} {'All_Expl_Cost':<12} {'Cost':<8}\n")
            f.write("-" * 150 + "\n")
            
            # Data rows for this query
            query_data = df[df['Query'] == query]
            for _, row in query_data.iterrows():
                acc_threshold = row['Acc_Threshold'] if pd.notna(row['Acc_Threshold']) else 'disable'
                # Format cost for display
                cost_display = f"{row['Cost']:.6f}".rstrip('0').rstrip('.')
                if cost_display == '0':
                    cost_display = '0.000'
                
                # Format cost columns for display
                expr_cost_display = f"{row['Expression_Exploration_Cost']:.6f}".rstrip('0').rstrip('.')
                if expr_cost_display == '0':
                    expr_cost_display = '0.000'
                
                path_cost_display = f"{row['Path_Exploration_Cost']:.6f}".rstrip('0').rstrip('.')
                if path_cost_display == '0':
                    path_cost_display = '0.000'
                
                all_expl_cost_display = f"{row['All_Exploration_Cost']:.6f}".rstrip('0').rstrip('.')
                if all_expl_cost_display == '0':
                    all_expl_cost_display = '0.000'
                
                f.write(f"{acc_threshold:<25} {row['Strategy']:<12} "
                       f"{row['Best_Path_Index']:<8} {row['Total_Latency']:<10.2f} "
                       f"{row['Accuracy']:<8.2f} {row['Precision']:<8.2f} "
                       f"{row['Recall']:<8.2f} {row['F1']:<8.2f} "
                       f"{row['Input_Tokens']:<8} {row['Output_Tokens']:<8} "
                       f"{row['Exploitation_Input_Tokens']:<8} {row['Exploitation_Output_Tokens']:<8} "
                       f"{expr_cost_display:<10} {path_cost_display:<10} {all_expl_cost_display:<12} "
                       f"{cost_display:<8}\n")
            f.write("\n")
    
    print(f"Saved formatted text to {text_file}")

def main():
    input_file = "query_summary_table.csv"
    output_file = "query_summary_table_processed.csv"
    
    # Process the table
    df_processed = process_summary_table(input_file, output_file)
    
    print("\nProcessing completed!")
    print(f"Original entries: {len(pd.read_csv(input_file))}")
    print(f"Processed entries: {len(df_processed)}")
    print(f"Removed duplicates: {len(pd.read_csv(input_file)) - len(df_processed)}")
    
    # Show summary by query
    print("\nSummary by query:")
    for query in sorted(df_processed['Query'].unique()):
        query_data = df_processed[df_processed['Query'] == query]
        print(f"  {query}: {len(query_data)} entries")
        for strategy in sorted(query_data['Strategy'].unique()):
            strategy_data = query_data[query_data['Strategy'] == strategy]
            print(f"    {strategy}: {len(strategy_data)} entries")

if __name__ == "__main__":
    main()
