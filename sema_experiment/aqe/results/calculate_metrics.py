#!/usr/bin/env python3
"""
Comprehensive analysis script for AQE experiment results.
Extracts performance metrics from profile files and calculates accuracy metrics.
"""

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

class AQEAnalyzer:
    def __init__(self, results_dir, labels_dir):
        self.results_dir = Path(results_dir)
        self.labels_dir = Path(labels_dir)
        self.profile_metrics = defaultdict(lambda: defaultdict(list))
        self.expression_metrics = defaultdict(lambda: defaultdict(list))
        self.path_metrics = defaultdict(lambda: defaultdict(list))
        self.accuracy_metrics = defaultdict(lambda: defaultdict(list))
        
    def extract_profile_metrics(self, profile_file):
        """Extract timing and performance metrics from profile file."""
        try:
            with open(profile_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            metrics = {}
            
            # Check if this is a JSON file or text profile file
            if profile_file.suffix == '.json':
                try:
                    # Try to parse as JSON first
                    data = json.loads(content)
                    metrics['total_runtime'] = data.get('latency', 0)
                    
                    # Extract optimizer and planner timing information
                    metrics['optimizer_time'] = data.get('all_optimizers', 0)
                    metrics['planner_time'] = data.get('planner', 0)
                    metrics['physical_planner_time'] = data.get('physical_planner', 0)
                    
                    # Extract detailed optimizer timings
                    optimizer_metrics = {}
                    for key, value in data.items():
                        if key.startswith('optimizer_') and key != 'all_optimizers':
                            optimizer_metrics[key] = value
                    metrics['optimizer_details'] = optimizer_metrics
                    
                    # Find SEM_FILTER_MULTIPLEXER or SEM_FILTER node to extract exploration times and token info
                    def find_sem_filter_node(node):
                        if node.get('operator_type') in ['SEM_FILTER_MULTIPLEXER', 'SEM_FILTER']:
                            return node
                        for child in node.get('children', []):
                            result = find_sem_filter_node(child)
                            if result:
                                return result
                        return None
                    
                    sem_filter = find_sem_filter_node(data)
                    if sem_filter:
                        extra_info = sem_filter.get('extra_info', {})
                        
                        # For SEM_FILTER_MULTIPLEXER, extract exploration times
                        if sem_filter.get('operator_type') == 'SEM_FILTER_MULTIPLEXER':
                            metrics['path_exploration_time'] = float(extra_info.get('path_exploration_time_ms', 0)) / 1000.0
                            metrics['expression_exploration_time'] = float(extra_info.get('expression_exploration_time_ms', 0)) / 1000.0
                            metrics['exploitation_time'] = float(extra_info.get('exploitation_time_ms', 0)) / 1000.0
                        else:
                            # For SEM_FILTER, set exploration times to 0
                            metrics['path_exploration_time'] = 0.0
                            metrics['expression_exploration_time'] = 0.0
                            metrics['exploitation_time'] = 0.0
                        
                        # Extract token counts - use total tokens for semantic filter
                        if sem_filter.get('operator_type') == 'SEM_FILTER_MULTIPLEXER':
                            # For SEM_FILTER_MULTIPLEXER, use total tokens
                            metrics['input_tokens'] = int(extra_info.get('total_input_tokens', 0))
                            metrics['output_tokens'] = int(extra_info.get('total_output_tokens', 0))
                            
                            # Extract exploration and exploitation token counts
                            metrics['expression_exploration_input_tokens'] = int(extra_info.get('expression_exploration_input_tokens', 0))
                            metrics['expression_exploration_output_tokens'] = int(extra_info.get('expression_exploration_output_tokens', 0))
                            metrics['path_exploration_input_tokens'] = int(extra_info.get('path_exploration_input_tokens', 0))
                            metrics['path_exploration_output_tokens'] = int(extra_info.get('path_exploration_output_tokens', 0))
                            metrics['exploitation_input_tokens'] = int(extra_info.get('exploitation_input_tokens', 0))
                            metrics['exploitation_output_tokens'] = int(extra_info.get('exploitation_output_tokens', 0))
                        else:
                            # For SEM_FILTER, use regular tokens
                            metrics['input_tokens'] = int(extra_info.get('input_tokens', 0))
                            metrics['output_tokens'] = int(extra_info.get('output_tokens', 0))
                            
                            # Set exploration and exploitation tokens to 0 for SEM_FILTER
                            metrics['expression_exploration_input_tokens'] = 0
                            metrics['expression_exploration_output_tokens'] = 0
                            metrics['path_exploration_input_tokens'] = 0
                            metrics['path_exploration_output_tokens'] = 0
                            metrics['exploitation_input_tokens'] = 0
                            metrics['exploitation_output_tokens'] = 0
                        
                        # Extract best path index (only available in SEM_FILTER_MULTIPLEXER)
                        if sem_filter.get('operator_type') == 'SEM_FILTER_MULTIPLEXER':
                            metrics['best_path_index'] = int(extra_info.get('best_path_index', 0))
                        else:
                            metrics['best_path_index'] = 0
                        
                        # Extract or calculate cost
                        if sem_filter.get('operator_type') == 'SEM_FILTER_MULTIPLEXER':
                            # For SEM_FILTER_MULTIPLEXER, use total_cost
                            metrics['cost'] = float(extra_info.get('total_cost', 0)) / 1e6
                        else:
                            # For SEM_FILTER, use regular cost or calculate
                            if 'cost' in extra_info:
                                metrics['cost'] = float(extra_info.get('cost', 0)) / 1e6
                            else:
                                # Calculate cost using formula: input_token * 0.04 + output_token * 0.13
                                input_tokens = int(extra_info.get('input_tokens', 0))
                                output_tokens = int(extra_info.get('output_tokens', 0))
                                metrics['cost'] = (input_tokens * 0.04 + output_tokens * 0.13) / 1e6
                    else:
                        metrics['path_exploration_time'] = 0.0
                        metrics['expression_exploration_time'] = 0.0
                        metrics['exploitation_time'] = 0.0
                        metrics['input_tokens'] = 0
                        metrics['output_tokens'] = 0
                        metrics['expression_exploration_input_tokens'] = 0
                        metrics['expression_exploration_output_tokens'] = 0
                        metrics['path_exploration_input_tokens'] = 0
                        metrics['path_exploration_output_tokens'] = 0
                        metrics['exploitation_input_tokens'] = 0
                        metrics['exploitation_output_tokens'] = 0
                        metrics['best_path_index'] = 0
                        metrics['cost'] = 0.0
                except json.JSONDecodeError:
                    # If JSON parsing fails, treat as text profile
                    import re
                    total_time_match = re.search(r'Total Time:\s*([\d.]+)s', content)
                    if total_time_match:
                        metrics['total_runtime'] = float(total_time_match.group(1))
                    else:
                        metrics['total_runtime'] = 0.0
                    
                    # For text profile files, set exploration times to 0
                    metrics['path_exploration_time'] = 0.0
                    metrics['expression_exploration_time'] = 0.0
                    metrics['exploitation_time'] = 0.0
                    metrics['optimizer_time'] = 0.0
                    metrics['planner_time'] = 0.0
                    metrics['physical_planner_time'] = 0.0
                    metrics['optimizer_details'] = {}
                    
                    # For text profile files, set token counts and cost to 0
                    metrics['input_tokens'] = 0
                    metrics['output_tokens'] = 0
                    metrics['expression_exploration_input_tokens'] = 0
                    metrics['expression_exploration_output_tokens'] = 0
                    metrics['path_exploration_input_tokens'] = 0
                    metrics['path_exploration_output_tokens'] = 0
                    metrics['exploitation_input_tokens'] = 0
                    metrics['exploitation_output_tokens'] = 0
                    metrics['best_path_index'] = 0
                    metrics['cost'] = 0.0
            else:
                # Text profile file
                import re
                total_time_match = re.search(r'Total Time:\s*([\d.]+)s', content)
                if total_time_match:
                    metrics['total_runtime'] = float(total_time_match.group(1))
                else:
                    metrics['total_runtime'] = 0.0
                
                # For text profile files, set exploration times to 0
                metrics['path_exploration_time'] = 0.0
                metrics['expression_exploration_time'] = 0.0
                metrics['exploitation_time'] = 0.0
                metrics['optimizer_time'] = 0.0
                metrics['planner_time'] = 0.0
                metrics['physical_planner_time'] = 0.0
                metrics['optimizer_details'] = {}
                
                # For text profile files, set token counts and cost to 0
                metrics['input_tokens'] = 0
                metrics['output_tokens'] = 0
                metrics['expression_exploration_input_tokens'] = 0
                metrics['expression_exploration_output_tokens'] = 0
                metrics['path_exploration_input_tokens'] = 0
                metrics['path_exploration_output_tokens'] = 0
                metrics['exploitation_input_tokens'] = 0
                metrics['exploitation_output_tokens'] = 0
                metrics['best_path_index'] = 0
                metrics['cost'] = 0.0
            
            return metrics
        except Exception as e:
            print(f"Error processing {profile_file}: {e}")
            return None
    
    def extract_expression_metrics(self, profile_file):
        """Extract expression selectivity and similarity scores from profile file."""
        try:
            with open(profile_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            metrics = {}
            
            # Check if this is a JSON file or text profile file
            if profile_file.suffix == '.json':
                try:
                    # Try to parse as JSON first
                    data = json.loads(content)
                    
                    # Navigate to SEM_FILTER_MULTIPLEXER node
                    def find_sem_filter_node(node):
                        if node.get('operator_type') == 'SEM_FILTER_MULTIPLEXER':
                            return node
                        for child in node.get('children', []):
                            result = find_sem_filter_node(child)
                            if result:
                                return result
                        return None
                    
                    sem_filter = find_sem_filter_node(data)
                    if not sem_filter:
                        metrics['selectivities'] = []
                        metrics['similarities'] = []
                        return metrics
                    
                    extra_info = sem_filter.get('extra_info', {})
                    
                    # Extract selectivity scores
                    selectivities = []
                    for i in range(10):  # Check up to 10 expressions
                        key = f'expr_{i}_selectivity'
                        if key in extra_info:
                            selectivities.append(float(extra_info[key]))
                        else:
                            break
                    
                    metrics['selectivities'] = selectivities
                    
                    # Extract similarity scores
                    similarities = []
                    for i in range(10):  # Check up to 10 similarity pairs
                        key = f'similarity_{i}'
                        if key in extra_info:
                            sim_str = extra_info[key]
                            # Extract score from string like "expr_0_vs_expr_1: score=0.602783"
                            if 'score=' in sim_str:
                                score = float(sim_str.split('score=')[1])
                                similarities.append(score)
                        else:
                            break
                    
                    metrics['similarities'] = similarities
                    
                except json.JSONDecodeError:
                    # If JSON parsing fails, treat as text profile
                    metrics['selectivities'] = []
                    metrics['similarities'] = []
            else:
                # Text profile file - no expression metrics available
                metrics['selectivities'] = []
                metrics['similarities'] = []
            
            return metrics
        except Exception as e:
            print(f"Error extracting expression metrics from {profile_file}: {e}")
            return None
    
    def extract_path_info(self, profile_file):
        """Extract path-related information from profile file."""
        try:
            with open(profile_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            metrics = {}
            
            # Check if this is a JSON file or text profile file
            if profile_file.suffix == '.json':
                try:
                    # Try to parse as JSON first
                    data = json.loads(content)
                    
                    # Navigate to SEM_FILTER_MULTIPLEXER node
                    def find_sem_filter_node(node):
                        if node.get('operator_type') == 'SEM_FILTER_MULTIPLEXER':
                            return node
                        for child in node.get('children', []):
                            result = find_sem_filter_node(child)
                            if result:
                                return result
                        return None
                    
                    sem_filter = find_sem_filter_node(data)
                    if not sem_filter:
                        # Set default values for configurations without SEM_FILTER_MULTIPLEXER
                        metrics['expression_count'] = 0
                        metrics['input_tokens'] = 0
                        metrics['output_tokens'] = 0
                        metrics['parse_success'] = 0
                        metrics['parse_failure'] = 0
                        metrics['parse_success_rate'] = '0%'
                        return metrics
                    
                    extra_info = sem_filter.get('extra_info', {})
                    
                    # Extract path information
                    metrics['expression_count'] = int(extra_info.get('expression_count', 0))
                    
                    # Use total tokens for SEM_FILTER_MULTIPLEXER, regular tokens for SEM_FILTER
                    if sem_filter.get('operator_type') == 'SEM_FILTER_MULTIPLEXER':
                        metrics['input_tokens'] = int(extra_info.get('total_input_tokens', 0))
                        metrics['output_tokens'] = int(extra_info.get('total_output_tokens', 0))
                    else:
                        metrics['input_tokens'] = int(extra_info.get('input_tokens', 0))
                        metrics['output_tokens'] = int(extra_info.get('output_tokens', 0))
                    
                    metrics['parse_success'] = int(extra_info.get('parse_success', 0))
                    metrics['parse_failure'] = int(extra_info.get('parse_failure', 0))
                    metrics['parse_success_rate'] = extra_info.get('parse_success_rate', '0%')
                    
                except json.JSONDecodeError:
                    # If JSON parsing fails, treat as text profile
                    import re
                    
                    # Extract input_tokens
                    input_tokens_match = re.search(r'input_tokens:\s*(\d+)', content)
                    metrics['input_tokens'] = int(input_tokens_match.group(1)) if input_tokens_match else 0
                    
                    # Extract output_tokens
                    output_tokens_match = re.search(r'output_tokens:\s*(\d+)', content)
                    metrics['output_tokens'] = int(output_tokens_match.group(1)) if output_tokens_match else 0
                    
                    # Extract parse_success
                    parse_success_match = re.search(r'parse_success:\s*(\d+)', content)
                    metrics['parse_success'] = int(parse_success_match.group(1)) if parse_success_match else 0
                    
                    # Extract parse_failure
                    parse_failure_match = re.search(r'parse_failure:\s*(\d+)', content)
                    metrics['parse_failure'] = int(parse_failure_match.group(1)) if parse_failure_match else 0
                    
                    # Extract parse_success_rate
                    parse_rate_match = re.search(r'parse_success_rate:\s*([\d.]+%)', content)
                    metrics['parse_success_rate'] = parse_rate_match.group(1) if parse_rate_match else '0%'
                    
                    # For text profile files, expression_count is 0
                    metrics['expression_count'] = 0
            else:
                # Text profile file
                import re
                
                # Extract input_tokens
                input_tokens_match = re.search(r'input_tokens:\s*(\d+)', content)
                metrics['input_tokens'] = int(input_tokens_match.group(1)) if input_tokens_match else 0
                
                # Extract output_tokens
                output_tokens_match = re.search(r'output_tokens:\s*(\d+)', content)
                metrics['output_tokens'] = int(output_tokens_match.group(1)) if output_tokens_match else 0
                
                # Extract parse_success
                parse_success_match = re.search(r'parse_success:\s*(\d+)', content)
                metrics['parse_success'] = int(parse_success_match.group(1)) if parse_success_match else 0
                
                # Extract parse_failure
                parse_failure_match = re.search(r'parse_failure:\s*(\d+)', content)
                metrics['parse_failure'] = int(parse_failure_match.group(1)) if parse_failure_match else 0
                
                # Extract parse_success_rate
                parse_rate_match = re.search(r'parse_success_rate:\s*([\d.]+%)', content)
                metrics['parse_success_rate'] = parse_rate_match.group(1) if parse_rate_match else '0%'
                
                # For text profile files, expression_count is 0
                metrics['expression_count'] = 0
            
            return metrics
        except Exception as e:
            print(f"Error extracting path info from {profile_file}: {e}")
            return None
    
    def calculate_accuracy_metrics(self, result_file, query_name):
        """Calculate accuracy, precision, recall, f1-score based on result and labels."""
        try:
            # Load result file
            result_df = pd.read_csv(result_file)
            # Determine the correct column name for result file
            result_col = None
            for col in result_df.columns:
                if 'id' in col.lower() or 'rowid' in col.lower():
                    result_col = col
                    break
            if result_col is None:
                print(f"Could not find ID column in {result_file}")
                return None
            result_ids = set(result_df[result_col].astype(str))
            
            # Load all labels (universe)
            all_file = self.labels_dir / 'all' / f'{query_name}_all.csv'
            all_df = pd.read_csv(all_file)
            # Determine the correct column name for all file
            all_col = None
            for col in all_df.columns:
                if 'id' in col.lower():
                    all_col = col
                    break
            if all_col is None:
                print(f"Could not find ID column in {all_file}")
                return None
            all_ids = set(all_df[all_col].astype(str))
            
            # Load ground truth labels
            label_file = self.labels_dir / 'label' / f'{query_name}_label.csv'
            label_df = pd.read_csv(label_file)
            # Determine the correct column name for label file
            label_col = None
            for col in label_df.columns:
                if 'id' in col.lower():
                    label_col = col
                    break
            if label_col is None:
                print(f"Could not find ID column in {label_file}")
                return None
            label_ids = set(label_df[label_col].astype(str))
            
            # Create binary vectors for comparison
            # All possible items
            all_items = sorted(list(all_ids))
            
            # Ground truth (1 if in label, 0 if not)
            y_true = [1 if str(item) in label_ids else 0 for item in all_items]
            
            # Predicted (1 if in result, 0 if not)
            y_pred = [1 if str(item) in result_ids else 0 for item in all_items]
            
            # Calculate metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            return {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'result_count': len(result_ids),
                'label_count': len(label_ids),
                'all_count': len(all_ids)
            }
        except Exception as e:
            print(f"Error calculating accuracy metrics for {query_name}: {e}")
            return None
    
    def process_all_configurations(self):
        """Process all configuration directories and extract metrics."""
        print("Processing all configurations...")
        
        # Get all configuration directories
        config_dirs = [d for d in self.results_dir.iterdir() if d.is_dir()]
        
        for config_dir in config_dirs:
            config_name = config_dir.name
            print(f"Processing configuration: {config_name}")
            
            # Process each run (1, 2, 3)
            for run_num in [1, 2, 3]:
                run_dir = config_dir / str(run_num)
                if not run_dir.exists():
                    continue
                
                print(f"  Processing run {run_num}")
                
                # Process each query - only process profile files, not log files
                for profile_file in run_dir.glob('*_profile_run*.json'):
                    query_name = profile_file.stem.split('_profile_run')[0]
                    
                    # Extract profile metrics
                    profile_metrics = self.extract_profile_metrics(profile_file)
                    if profile_metrics:
                        for key, value in profile_metrics.items():
                            self.profile_metrics[config_name][f"{query_name}_{key}"].append(value)
                    
                    # Extract expression metrics
                    expr_metrics = self.extract_expression_metrics(profile_file)
                    if expr_metrics:
                        for key, value in expr_metrics.items():
                            self.expression_metrics[config_name][f"{query_name}_{key}"].append(value)
                    
                    # Extract path info
                    path_metrics = self.extract_path_info(profile_file)
                    if path_metrics:
                        for key, value in path_metrics.items():
                            self.path_metrics[config_name][f"{query_name}_{key}"].append(value)
                    
                    # Calculate accuracy metrics
                    result_file = run_dir / f'{query_name}_result.csv'
                    if result_file.exists():
                        acc_metrics = self.calculate_accuracy_metrics(result_file, query_name)
                        if acc_metrics:
                            for key, value in acc_metrics.items():
                                self.accuracy_metrics[config_name][f"{query_name}_{key}"].append(value)
    
    def calculate_averages(self):
        """Calculate average values for all metrics across the three runs."""
        print("Calculating averages...")
        
        # Calculate averages for profile metrics
        profile_averages = {}
        for config, queries in self.profile_metrics.items():
            profile_averages[config] = {}
            for metric, values in queries.items():
                if values:
                    if 'optimizer_details' in metric:
                        # For optimizer details, calculate average of each optimizer metric
                        all_details = [v for v in values if isinstance(v, dict)]
                        if all_details:
                            # Get all unique optimizer keys
                            all_keys = set()
                            for detail_dict in all_details:
                                all_keys.update(detail_dict.keys())
                            
                            # Calculate average for each optimizer metric
                            avg_details = {}
                            for key in all_keys:
                                key_values = [d.get(key, 0) for d in all_details if key in d]
                                if key_values:
                                    avg_details[key] = np.mean(key_values)
                            profile_averages[config][metric] = avg_details
                    else:
                        profile_averages[config][metric] = np.mean(values)
        
        # Calculate averages for expression metrics
        expression_averages = {}
        for config, queries in self.expression_metrics.items():
            expression_averages[config] = {}
            for metric, values in queries.items():
                if values:
                    if 'selectivities' in metric or 'similarities' in metric:
                        # For lists, calculate average of each position
                        all_lists = [v for v in values if isinstance(v, list)]
                        if all_lists:
                            max_len = max(len(lst) for lst in all_lists)
                            avg_list = []
                            for i in range(max_len):
                                pos_values = [lst[i] for lst in all_lists if i < len(lst)]
                                if pos_values:
                                    avg_list.append(np.mean(pos_values))
                            expression_averages[config][metric] = avg_list
                    else:
                        expression_averages[config][metric] = np.mean(values)
        
        # Calculate averages for path metrics
        path_averages = {}
        for config, queries in self.path_metrics.items():
            path_averages[config] = {}
            for metric, values in queries.items():
                if values:
                    # Handle string values (like parse_success_rate)
                    if metric.endswith('_rate') or any(isinstance(v, str) for v in values):
                        # For string values, take the most common value
                        from collections import Counter
                        path_averages[config][metric] = Counter(values).most_common(1)[0][0]
                    else:
                        # For numeric values, calculate mean
                        try:
                            path_averages[config][metric] = np.mean(values)
                        except (TypeError, ValueError):
                            # If conversion fails, take the most common value
                            from collections import Counter
                            path_averages[config][metric] = Counter(values).most_common(1)[0][0]
        
        # Calculate averages for accuracy metrics
        accuracy_averages = {}
        for config, queries in self.accuracy_metrics.items():
            accuracy_averages[config] = {}
            for metric, values in queries.items():
                if values:
                    accuracy_averages[config][metric] = np.mean(values)
        
        return profile_averages, expression_averages, path_averages, accuracy_averages
    
    def save_results(self, profile_averages, expression_averages, path_averages, accuracy_averages):
        """Save all results to CSV files."""
        print("Saving results...")
        
        # Save profile metrics
        profile_df = pd.DataFrame(profile_averages).T
        profile_df.to_csv('profile_metrics_averages.csv')
        print("Saved profile_metrics_averages.csv")
        
        # Save expression metrics
        expression_df = pd.DataFrame(expression_averages).T
        expression_df.to_csv('expression_metrics_averages.csv')
        print("Saved expression_metrics_averages.csv")
        
        # Save path metrics
        path_df = pd.DataFrame(path_averages).T
        path_df.to_csv('path_metrics_averages.csv')
        print("Saved path_metrics_averages.csv")
        
        # Save accuracy metrics
        accuracy_df = pd.DataFrame(accuracy_averages).T
        accuracy_df.to_csv('accuracy_metrics_averages.csv')
        print("Saved accuracy_metrics_averages.csv")
        
        # Create summary report
        self.create_summary_report(profile_averages, expression_averages, path_averages, accuracy_averages)
    
    def create_summary_report(self, profile_averages, expression_averages, path_averages, accuracy_averages):
        """Create a comprehensive summary report."""
        print("Creating summary report...")
        
        with open('analysis_summary.txt', 'w') as f:
            f.write("AQE Experiment Analysis Summary\n")
            f.write("=" * 50 + "\n\n")
            
            # Profile metrics summary
            f.write("1. PROFILE METRICS (Average across 3 runs)\n")
            f.write("-" * 40 + "\n")
            for config, metrics in profile_averages.items():
                f.write(f"\nConfiguration: {config}\n")
                for query_metric, value in metrics.items():
                    if 'total_runtime' in query_metric:
                        f.write(f"  {query_metric}: {value:.4f} seconds\n")
                    elif 'time' in query_metric and 'optimizer_details' not in query_metric:
                        f.write(f"  {query_metric}: {value:.4f} seconds\n")
                    elif 'tokens' in query_metric:
                        f.write(f"  {query_metric}: {value}\n")
                    elif 'exploration' in query_metric and 'tokens' in query_metric:
                        f.write(f"  {query_metric}: {value}\n")
                    elif 'exploitation' in query_metric and 'tokens' in query_metric:
                        f.write(f"  {query_metric}: {value}\n")
                    elif 'cost' in query_metric:
                        f.write(f"  {query_metric}: {value:.6f}\n")
                    elif 'optimizer_details' in query_metric:
                        f.write(f"  {query_metric}: {len(value)} optimizer metrics\n")
                        # Show top 5 optimizer metrics by time
                        if isinstance(value, dict):
                            sorted_metrics = sorted(value.items(), key=lambda x: x[1], reverse=True)[:5]
                            for opt_name, opt_time in sorted_metrics:
                                f.write(f"    {opt_name}: {opt_time:.6f} seconds\n")
            
            # Expression metrics summary
            f.write("\n\n2. EXPRESSION METRICS (Average across 3 runs)\n")
            f.write("-" * 40 + "\n")
            for config, metrics in expression_averages.items():
                f.write(f"\nConfiguration: {config}\n")
                for query_metric, value in metrics.items():
                    if 'selectivities' in query_metric:
                        f.write(f"  {query_metric}: {value}\n")
                    elif 'similarities' in query_metric:
                        f.write(f"  {query_metric}: {value}\n")
            
            # Path metrics summary
            f.write("\n\n3. PATH METRICS (Average across 3 runs)\n")
            f.write("-" * 40 + "\n")
            for config, metrics in path_averages.items():
                f.write(f"\nConfiguration: {config}\n")
                for query_metric, value in metrics.items():
                    f.write(f"  {query_metric}: {value}\n")
            
            # Accuracy metrics summary
            f.write("\n\n4. ACCURACY METRICS (Average across 3 runs)\n")
            f.write("-" * 40 + "\n")
            for config, metrics in accuracy_averages.items():
                f.write(f"\nConfiguration: {config}\n")
                for query_metric, value in metrics.items():
                    if any(metric in query_metric for metric in ['accuracy', 'precision', 'recall', 'f1_score']):
                        f.write(f"  {query_metric}: {value:.4f}\n")
                    else:
                        f.write(f"  {query_metric}: {value}\n")
        
        print("Saved analysis_summary.txt")
    
    def create_query_summary_table(self, profile_averages, expression_averages, path_averages, accuracy_averages):
        """Create a comprehensive summary table for each query."""
        print("Creating query summary table...")
        
        # Get all unique queries from the data
        all_queries = set()
        for config, metrics in profile_averages.items():
            for metric_name in metrics.keys():
                if '_total_runtime' in metric_name:
                    query = metric_name.replace('_total_runtime', '')
                    all_queries.add(query)
        
        # Sort queries
        all_queries = sorted(list(all_queries))
        
        # Create summary data
        summary_data = []
        
        for query in all_queries:
            for config in profile_averages.keys():
                # Extract configuration details
                if 'latency_first' in config:
                    strategy = 'latency_first'
                    acc_threshold = config.replace('_latency_first', '')
                elif 'cost_first' in config:
                    strategy = 'cost_first'
                    acc_threshold = config.replace('_cost_first', '')
                elif config.startswith('accuracy_') and ('_latency_first' not in config and '_cost_first' not in config):
                    # Handle standalone accuracy threshold directories like "accuracy_1"
                    strategy = 'accuracy_1'
                    acc_threshold = config.replace('accuracy_', '')
                else:
                    strategy = 'disable'
                    acc_threshold = 'N/A'
                
                # Get best path index
                best_path_index = profile_averages[config].get(f'{query}_best_path_index', 0)
                
                # Extract profile metrics
                total_latency = profile_averages[config].get(f'{query}_total_runtime', 0)
                exploration_latency = profile_averages[config].get(f'{query}_path_exploration_time', 0) + \
                                   profile_averages[config].get(f'{query}_expression_exploration_time', 0)
                exploitation_latency = profile_averages[config].get(f'{query}_exploitation_time', 0)
                optimizer_latency = profile_averages[config].get(f'{query}_optimizer_time', 0)
                planner_latency = profile_averages[config].get(f'{query}_planner_time', 0)
                expression_exploration_latency = profile_averages[config].get(f'{query}_expression_exploration_time', 0)
                path_exploration_latency = profile_averages[config].get(f'{query}_path_exploration_time', 0)
                
                # Extract accuracy metrics
                accuracy = accuracy_averages[config].get(f'{query}_accuracy', 0)
                precision = accuracy_averages[config].get(f'{query}_precision', 0)
                recall = accuracy_averages[config].get(f'{query}_recall', 0)
                f1 = accuracy_averages[config].get(f'{query}_f1_score', 0)
                
                # Extract token and cost metrics
                input_tokens = profile_averages[config].get(f'{query}_input_tokens', 0)
                output_tokens = profile_averages[config].get(f'{query}_output_tokens', 0)
                expression_exploration_input_tokens = profile_averages[config].get(f'{query}_expression_exploration_input_tokens', 0)
                expression_exploration_output_tokens = profile_averages[config].get(f'{query}_expression_exploration_output_tokens', 0)
                path_exploration_input_tokens = profile_averages[config].get(f'{query}_path_exploration_input_tokens', 0)
                path_exploration_output_tokens = profile_averages[config].get(f'{query}_path_exploration_output_tokens', 0)
                exploitation_input_tokens = profile_averages[config].get(f'{query}_exploitation_input_tokens', 0)
                exploitation_output_tokens = profile_averages[config].get(f'{query}_exploitation_output_tokens', 0)
                cost = profile_averages[config].get(f'{query}_cost', 0)
                
                summary_data.append({
                    'Query': query,
                    'Acc_Threshold': acc_threshold,
                    'Strategy': strategy,
                    'Best_Path_Index': best_path_index,
                    'Total_Latency': total_latency,
                    'Exploration_Latency': exploration_latency,
                    'Exploitation_Latency': exploitation_latency,
                    'Optimizer_Latency': optimizer_latency,
                    'Planner_Latency': planner_latency,
                    'Expression_Exploration_Latency': expression_exploration_latency,
                    'Path_Exploration_Latency': path_exploration_latency,
                    'Accuracy': accuracy,
                    'Precision': precision,
                    'Recall': recall,
                    'F1': f1,
                    'Input_Tokens': input_tokens,
                    'Output_Tokens': output_tokens,
                    'Expression_Exploration_Input_Tokens': expression_exploration_input_tokens,
                    'Expression_Exploration_Output_Tokens': expression_exploration_output_tokens,
                    'Path_Exploration_Input_Tokens': path_exploration_input_tokens,
                    'Path_Exploration_Output_Tokens': path_exploration_output_tokens,
                    'Exploitation_Input_Tokens': exploitation_input_tokens,
                    'Exploitation_Output_Tokens': exploitation_output_tokens,
                    'Cost': cost
                })
        
        # Create DataFrame and save
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv('query_summary_table.csv', index=False)
        print("Saved query_summary_table.csv")
        
        # Also create a formatted text version
        with open('query_summary_table.txt', 'w') as f:
            f.write("Query Summary Table\n")
            f.write("=" * 100 + "\n\n")
            
            for query in all_queries:
                f.write(f"Query: {query}\n")
                f.write("-" * 50 + "\n")
                f.write(f"{'Config':<25} {'Strategy':<12} {'Best_Path':<8} {'Total_Lat':<10} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8} {'In_Tok':<8} {'Out_Tok':<8} {'Expr_Exp_In':<10} {'Expr_Exp_Out':<11} {'Path_Exp_In':<10} {'Path_Exp_Out':<11} {'Exp_In':<8} {'Exp_Out':<9} {'Cost':<8}\n")
                f.write("-" * 100 + "\n")
                
                query_data = summary_df[summary_df['Query'] == query]
                for _, row in query_data.iterrows():
                    f.write(f"{config:<25} {row['Strategy']:<12} {row['Best_Path_Index']:<8} {row['Total_Latency']:<10.4f} "
                           f"{row['Accuracy']:<8.4f} {row['Precision']:<8.4f} {row['Recall']:<8.4f} "
                           f"{row['F1']:<8.4f} {row['Input_Tokens']:<8} {row['Output_Tokens']:<8} "
                           f"{row['Expression_Exploration_Input_Tokens']:<10} {row['Expression_Exploration_Output_Tokens']:<11} "
                           f"{row['Path_Exploration_Input_Tokens']:<10} {row['Path_Exploration_Output_Tokens']:<11} "
                           f"{row['Exploitation_Input_Tokens']:<8} {row['Exploitation_Output_Tokens']:<9} "
                           f"{row['Cost']:<8.4f}\n")
                f.write("\n")
        
        print("Saved query_summary_table.txt")
        return summary_df
    
    def run_analysis(self):
        """Run the complete analysis pipeline."""
        print("Starting AQE experiment analysis...")
        print(f"Results directory: {self.results_dir}")
        print(f"Labels directory: {self.labels_dir}")
        
        # Process all configurations
        self.process_all_configurations()
        
        # Calculate averages
        profile_averages, expression_averages, path_averages, accuracy_averages = self.calculate_averages()
        
        # Save results
        self.save_results(profile_averages, expression_averages, path_averages, accuracy_averages)
        
        # Create query summary table
        summary_df = self.create_query_summary_table(profile_averages, expression_averages, path_averages, accuracy_averages)
        
        print("\nAnalysis completed successfully!")
        print("Generated files:")
        print("- profile_metrics_averages.csv")
        print("- expression_metrics_averages.csv") 
        print("- path_metrics_averages.csv")
        print("- accuracy_metrics_averages.csv")
        print("- analysis_summary.txt")
        print("- query_summary_table.csv")
        print("- query_summary_table.txt")

def main():
    # Set up paths
    results_dir = "/home/qikangkang/DuckDB-S/sema_experiment/aqe/results"
    labels_dir = "/home/qikangkang/DuckDB-S/sema_experiment/aqe/labels"
    
    # Create analyzer and run analysis
    analyzer = AQEAnalyzer(results_dir, labels_dir)
    analyzer.run_analysis()

if __name__ == "__main__":
    main()
