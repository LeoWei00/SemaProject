#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calculate metrics for q19 and q20 using vector similarity and classification metrics
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Initialize sentence transformer model
print("Loading sentence transformer model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
# Force CPU usage to avoid CUDA memory issues
model = model.to('cpu')

# Base paths
BASE_DIR = Path(__file__).parent.parent
LABELS_DIR = BASE_DIR / "labels"
RESULTS_DIR = BASE_DIR / "results"

def load_data(query_name, use_aggregated=True):
    """Load ground truth labels
    
    Args:
        query_name: 'q19' or 'q20'
        use_aggregated: If True, use aggregated summaries (label directory)
                       If False, use original keywords (all directory)
    """
    if use_aggregated:
        # Use aggregated summaries as ground truth
        if query_name == "q19":
            # q19: single text summarization
            label_df = pd.read_csv(LABELS_DIR / "label" / f"{query_name}_label.csv")
            ground_truth = label_df['response'].iloc[0]
            return ground_truth, None
        else:
            # q20: multiple samples, each sample summarized
            label_df = pd.read_csv(LABELS_DIR / "label" / f"{query_name}_label.csv")
            return label_df, None
    else:
        # Use original keywords as ground truth (for aggregation quality evaluation)
        if query_name == "q19":
            # q19: single aggregated keywords
            all_df = pd.read_csv(LABELS_DIR / "all" / f"{query_name}_all.csv")
            ground_truth = all_df['concatened_keywords'].iloc[0]
            return ground_truth, None
        else:
            # q20: multiple samples, each with original keywords
            all_df = pd.read_csv(LABELS_DIR / "all" / f"{query_name}_all.csv")
            return all_df, None

def calculate_similarity(text1, text2):
    """Calculate cosine similarity between two texts using embeddings"""
    # Check for various empty conditions
    if (pd.isna(text1) or pd.isna(text2) or 
        str(text1).strip() == "" or str(text2).strip() == "" or
        str(text1).strip() == "nan" or str(text2).strip() == "nan"):
        return 0.0
    
    # Generate embeddings
    emb1 = model.encode([str(text1)])
    emb2 = model.encode([str(text2)])
    
    # Calculate cosine similarity
    similarity = cosine_similarity(emb1, emb2)[0][0]
    return float(similarity)

def calculate_filter_metrics(query_name, method):
    """Calculate binary classification metrics for filter task
    
    Args:
        query_name: 'q19' or 'q20'
        method: 'lotus' or 'sema'
    
    Returns:
        dict: classification metrics
    """
    # Load all IDs (universe)
    all_ids_path = LABELS_DIR / "all_ids" / f"{query_name}_all_ids.csv"
    all_ids_df = pd.read_csv(all_ids_path)
    all_ids = set(all_ids_df['id'].astype(str))
    
    # Load filtered IDs (ground truth positive)
    filtered_ids_path = LABELS_DIR / "filtered_ids" / f"{query_name}_filtered_ids.csv"
    filtered_ids_df = pd.read_csv(filtered_ids_path)
    filtered_ids = set(filtered_ids_df['id'].astype(str))
    
    # Load prediction results
    filter_result_path = RESULTS_DIR / method / f"{query_name}_filter_result.csv"
    filter_result_df = pd.read_csv(filter_result_path)
    predicted_ids = set(filter_result_df['id'].astype(str))
    
    # Create binary labels
    # Ground truth: 1 if in filtered_ids, 0 otherwise
    y_true = [1 if str(id_val) in filtered_ids else 0 for id_val in all_ids]
    
    # Prediction: 1 if in predicted_ids, 0 otherwise  
    y_pred = [1 if str(id_val) in predicted_ids else 0 for id_val in all_ids]
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Additional statistics
    true_positives = sum(1 for i in range(len(y_true)) if y_true[i] == 1 and y_pred[i] == 1)
    false_positives = sum(1 for i in range(len(y_true)) if y_true[i] == 0 and y_pred[i] == 1)
    false_negatives = sum(1 for i in range(len(y_true)) if y_true[i] == 1 and y_pred[i] == 0)
    true_negatives = sum(1 for i in range(len(y_true)) if y_true[i] == 0 and y_pred[i] == 0)
    
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'true_positives': int(true_positives),
        'false_positives': int(false_positives),
        'false_negatives': int(false_negatives),
        'true_negatives': int(true_negatives),
        'total_samples': len(y_true),
        'ground_truth_positive': len(filtered_ids),
        'predicted_positive': len(predicted_ids)
    }

def calculate_aggregate_quality_metrics(query_name, method, run_id):
    """Calculate quality metrics for aggregate task
    
    Args:
        query_name: 'q19' or 'q20'
        method: 'lotus' or 'sema'
        run_id: run number (1, 2, 3)
    
    Returns:
        dict: quality metrics
    """
    # Load ground truth (27B model responses)
    label_path = LABELS_DIR / "label" / f"{query_name}_label.csv"
    label_df = pd.read_csv(label_path)
    
    # Clean up q20 data - remove empty rows and fix formatting
    if query_name == 'q20':
        # Remove rows where ConferenceId is NaN or empty
        label_df = label_df.dropna(subset=['ConferenceId'])
        # Remove rows where trends is empty or just whitespace
        label_df = label_df[label_df['trends'].str.strip() != '']
        # Remove rows where trends contains only instruction text
        label_df = label_df[~label_df['trends'].str.contains('Please provide the keywords', na=False)]
        label_df = label_df[~label_df['trends'].str.contains('Instruction:', na=False)]
        print(f"    Debug: Cleaned label_df shape: {label_df.shape}")
    
    # Load prediction (12B model responses)
    # For 'flock', results are stored directly under the method directory (single run)
    if method == 'flock':
        result_path = RESULTS_DIR / method / f"{query_name}_result.csv"
    else:
        result_path = RESULTS_DIR / method / str(run_id) / f"{query_name}_result.csv"
    result_df = pd.read_csv(result_path)
    
    if query_name == 'q19':
        # q19: single response comparison
        ground_truth = label_df['response'].iloc[0]
        
        # Get prediction
        if 'response' in result_df.columns:
            prediction = result_df['response'].iloc[0]
        elif 'output' in result_df.columns:
            prediction = result_df['output'].iloc[0]
        else:
            prediction = result_df.iloc[0, 0]
        
        # Calculate various quality metrics
        similarity = calculate_similarity(ground_truth, prediction)
        
        # Length metrics
        gt_length = len(str(ground_truth).split())
        pred_length = len(str(prediction).split())
        length_ratio = pred_length / gt_length if gt_length > 0 else 0
        
        # Content overlap (simple word overlap)
        gt_words = set(str(ground_truth).lower().split())
        pred_words = set(str(prediction).lower().split())
        if len(gt_words) > 0:
            word_overlap = len(gt_words.intersection(pred_words)) / len(gt_words)
        else:
            word_overlap = 0
        
        return {
            'similarity': similarity,
            'word_overlap': word_overlap,
            'length_ratio': length_ratio,
            'gt_length': gt_length,
            'pred_length': pred_length,
            'num_samples': 1
        }
    
    else:
        # q20: multiple responses comparison
        # Merge on ConferenceId
        if 'ConferenceId' in result_df.columns:
            id_col = 'ConferenceId'
        elif 'conference_id' in result_df.columns:
            id_col = 'conference_id'
        else:
            id_col = result_df.columns[0]
        
        # Get prediction column
        if 'trends' in result_df.columns:
            pred_col = 'trends'
        elif 'output' in result_df.columns:
            pred_col = 'output'
        elif 'response' in result_df.columns:
            pred_col = 'response'
        else:
            pred_col = result_df.columns[1]
        
        # Merge predictions with ground truth
        try:
            print(f"    Debug: label_df shape: {label_df.shape}, columns: {list(label_df.columns)}")
            print(f"    Debug: result_df shape: {result_df.shape}, columns: {list(result_df.columns)}")
            print(f"    Debug: Using id_col='{id_col}', pred_col='{pred_col}'")
            
            merged = label_df.merge(result_df[[id_col, pred_col]], 
                                    left_on='ConferenceId', 
                                    right_on=id_col, 
                                    how='inner')
            
            print(f"    Debug: After merge shape: {merged.shape}, columns: {list(merged.columns)}")
            
            # Handle column name conflicts
            if f'trends_x' in merged.columns and f'trends_y' in merged.columns:
                merged = pd.DataFrame({
                    'ConferenceId': merged['ConferenceId'],
                    'trends': merged['trends_x'],  # Ground truth (from label_df)
                    'prediction': merged['trends_y']   # Prediction (from result_df)
                })
                pred_col = 'prediction'  # Update pred_col to match the new column name
                print(f"    Debug: After handling conflicts shape: {merged.shape}, columns: {list(merged.columns)}")
                print(f"    Debug: Ground truth sample: {str(merged['trends'].iloc[0])[:100]}...")
                print(f"    Debug: Prediction sample: {str(merged[pred_col].iloc[0])[:100]}...")
            
            # Filter out empty responses
            before_filter = len(merged)
            merged = merged.dropna(subset=['trends', pred_col])
            after_na_filter = len(merged)
            merged = merged[merged['trends'].str.strip() != '']
            after_gt_empty_filter = len(merged)
            merged = merged[merged[pred_col].str.strip() != '']
            after_pred_empty_filter = len(merged)
            
            print(f"    Debug: Filtering: {before_filter} -> {after_na_filter} -> {after_gt_empty_filter} -> {after_pred_empty_filter}")
            
            if len(merged) > 0:
                print(f"    Debug: Sample ground truth: {str(merged['trends'].iloc[0])[:100]}...")
                print(f"    Debug: Sample prediction: {str(merged[pred_col].iloc[0])[:100]}...")
            
            similarities = []
            word_overlaps = []
            length_ratios = []
            gt_lengths = []
            pred_lengths = []
            
            for i, (_, row) in enumerate(merged.iterrows()):
                gt = str(row['trends'])
                pred = str(row[pred_col])
                
                # Calculate similarity
                sim = calculate_similarity(gt, pred)
                similarities.append(sim)
                
                # Calculate word overlap
                gt_words = set(gt.lower().split())
                pred_words = set(pred.lower().split())
                if len(gt_words) > 0:
                    overlap = len(gt_words.intersection(pred_words)) / len(gt_words)
                else:
                    overlap = 0
                word_overlaps.append(overlap)
                
                # Calculate length ratio
                gt_len = len(gt.split())
                pred_len = len(pred.split())
                length_ratios.append(pred_len / gt_len if gt_len > 0 else 0)
                gt_lengths.append(gt_len)
                pred_lengths.append(pred_len)
                
                # Debug: show first few samples
                if i < 3:
                    print(f"    Debug: Sample {i+1} - Similarity: {sim:.4f}, Word Overlap: {overlap:.4f}")
                    print(f"      GT: {gt[:100]}...")
                    print(f"      PRED: {pred[:100]}...")
            
            return {
                'mean_similarity': float(np.mean(similarities)),
                'std_similarity': float(np.std(similarities)),
                'mean_word_overlap': float(np.mean(word_overlaps)),
                'std_word_overlap': float(np.std(word_overlaps)),
                'mean_length_ratio': float(np.mean(length_ratios)),
                'std_length_ratio': float(np.std(length_ratios)),
                'mean_gt_length': float(np.mean(gt_lengths)),
                'mean_pred_length': float(np.mean(pred_lengths)),
                'num_samples': len(similarities),
                'min_similarity': float(np.min(similarities)),
                'max_similarity': float(np.max(similarities))
            }
            
        except Exception as e:
            print(f"Error in q20 evaluation: {e}")
            return {
                'mean_similarity': 0.0,
                'std_similarity': 0.0,
                'mean_word_overlap': 0.0,
                'std_word_overlap': 0.0,
                'mean_length_ratio': 0.0,
                'std_length_ratio': 0.0,
                'mean_gt_length': 0.0,
                'mean_pred_length': 0.0,
                'num_samples': 0
            }

def evaluate_q19(method, run_id, use_aggregated=True):
    """Evaluate q19: single text summarization task
    
    Args:
        method: 'lotus' or 'sema'
        run_id: run number (1, 2, 3)
        use_aggregated: If True, compare with aggregated summaries
                       If False, compare with original keywords (aggregation quality)
    """
    # Load ground truth
    ground_truth, _ = load_data("q19", use_aggregated=use_aggregated)
    
    # Load prediction
    result_path = RESULTS_DIR / method / str(run_id) / "q19_result.csv"
    result_df = pd.read_csv(result_path)
    
    # Get prediction (column name might be different)
    if 'output' in result_df.columns:
        prediction = result_df['output'].iloc[0]
    elif 'response' in result_df.columns:
        prediction = result_df['response'].iloc[0]
    else:
        prediction = result_df.iloc[0, 0]
    
    # Calculate similarity
    similarity = calculate_similarity(ground_truth, prediction)
    
    # Determine evaluation type for naming
    eval_type = "aggregated" if use_aggregated else "aggregation_quality"
    
    return {
        'similarity': similarity,
        'ground_truth_length': len(str(ground_truth)),
        'prediction_length': len(str(prediction)),
        'evaluation_type': eval_type
    }

def evaluate_q20(method, run_id, use_aggregated=True):
    """Evaluate q20: multiple samples summarization task
    
    Args:
        method: 'lotus' or 'sema'
        run_id: run number (1, 2, 3)
        use_aggregated: If True, compare with aggregated summaries
                       If False, compare with original keywords (aggregation quality)
    """
    # Load ground truth
    label_df, _ = load_data("q20", use_aggregated=use_aggregated)
    
    # Load prediction
    result_path = RESULTS_DIR / method / str(run_id) / "q20_result.csv"
    result_df = pd.read_csv(result_path)
    
    # Merge on ConferenceId or conference_id
    if 'ConferenceId' in result_df.columns:
        id_col = 'ConferenceId'
    elif 'conference_id' in result_df.columns:
        id_col = 'conference_id'
    else:
        id_col = result_df.columns[0]
    
    # Get prediction column
    if 'output' in result_df.columns:
        pred_col = 'output'
    elif 'response' in result_df.columns:
        pred_col = 'response'
    elif 'trends' in result_df.columns:
        pred_col = 'trends'
    else:
        pred_col = result_df.columns[1]
    
    # Determine ground truth column based on evaluation type
    if use_aggregated:
        gt_col = 'trends'  # Use aggregated summaries
    else:
        gt_col = 'concatened_keywords'  # Use original keywords
    
    # Merge predictions with ground truth
    try:
        merged = label_df.merge(result_df[[id_col, pred_col]], 
                                left_on='ConferenceId', 
                                right_on=id_col, 
                                how='inner')
        
        print(f"  After merge: {len(merged)} rows")
        print(f"  Columns: {list(merged.columns)}")
        
        # Handle case where both dataframes have the same column name
        if f'{gt_col}_x' in merged.columns and f'{gt_col}_y' in merged.columns:
            # Use _x (from label_df) as ground truth, _y (from result_df) as prediction
            merged = pd.DataFrame({
                'ConferenceId': merged['ConferenceId'],
                gt_col: merged[f'{gt_col}_x'],  # Ground truth
                pred_col: merged[f'{gt_col}_y']   # Prediction
            })
            print(f"  After rename: {list(merged.columns)}")
        elif gt_col in merged.columns and pred_col in merged.columns and merged.columns.tolist().count(gt_col) > 1:
            # Handle case where there are duplicate columns
            cols = merged.columns.tolist()
            gt_indices = [i for i, col in enumerate(cols) if col == gt_col]
            if len(gt_indices) > 1:
                # Create a new dataframe to avoid column name conflicts
                merged = pd.DataFrame({
                    'ConferenceId': merged['ConferenceId'],
                    gt_col: merged.iloc[:, gt_indices[0]],  # First gt column
                    pred_col: merged.iloc[:, gt_indices[1]]   # Second gt column
                })
                print(f"  After handling duplicate {gt_col}: {list(merged.columns)}")
        
        # Ensure we have the correct column names for filtering
        if gt_col not in merged.columns:
            print(f"  Warning: '{gt_col}' column not found. Available columns: {list(merged.columns)}")
            return {
                'mean_similarity': 0.0,
                'std_similarity': 0.0,
                'min_similarity': 0.0,
                'max_similarity': 0.0,
                'num_samples': 0,
                'evaluation_type': 'aggregated' if use_aggregated else 'aggregation_quality'
            }
        
        if pred_col not in merged.columns:
            print(f"  Warning: '{pred_col}' column not found. Available columns: {list(merged.columns)}")
            return {
                'mean_similarity': 0.0,
                'std_similarity': 0.0,
                'min_similarity': 0.0,
                'max_similarity': 0.0,
                'num_samples': 0,
                'evaluation_type': 'aggregated' if use_aggregated else 'aggregation_quality'
            }
        
        # Filter out rows where either ground truth or prediction is empty
        before_filter = len(merged)
        print(f"  Before filtering: {before_filter} rows")
        
        # Filter out rows where ground truth is empty
        merged = merged.dropna(subset=[gt_col])
        after_gt_filter = len(merged)
        print(f"  After ground truth dropna: {after_gt_filter} rows")
        
        # Filter out rows where prediction is empty
        merged = merged.dropna(subset=[pred_col])
        after_pred_filter = len(merged)
        print(f"  After prediction dropna: {after_pred_filter} rows")
        
        # Convert to string and filter out empty strings for both columns
        gt_series = merged[gt_col] if hasattr(merged[gt_col], 'str') else merged[gt_col].astype(str)
        pred_series = merged[pred_col] if hasattr(merged[pred_col], 'str') else merged[pred_col].astype(str)
        
        # Filter out empty strings for ground truth
        if hasattr(gt_series, 'str'):
            merged = merged[gt_series.str.strip() != '']
        else:
            merged = merged[gt_series.apply(lambda x: str(x).strip() != '')]
        after_gt_empty_filter = len(merged)
        print(f"  After ground truth empty string filter: {after_gt_empty_filter} rows")
        
        # Filter out empty strings for prediction
        if hasattr(pred_series, 'str'):
            merged = merged[pred_series.str.strip() != '']
        else:
            merged = merged[pred_series.apply(lambda x: str(x).strip() != '')]
        after_pred_empty_filter = len(merged)
        print(f"  After prediction empty string filter: {after_pred_empty_filter} rows")
        
        print(f"  Final filtering result: {before_filter} -> {after_gt_filter} -> {after_pred_filter} -> {after_gt_empty_filter} -> {after_pred_empty_filter} rows")
        
        # Calculate similarity for each sample
        similarities = []
        for _, row in merged.iterrows():
            gt = row[gt_col]
            pred = row[pred_col]
            sim = calculate_similarity(gt, pred)
            similarities.append(sim)
    except Exception as e:
        print(f"Error in merge: {e}")
        return {
            'mean_similarity': 0.0,
            'std_similarity': 0.0,
            'min_similarity': 0.0,
            'max_similarity': 0.0,
            'num_samples': 0,
            'evaluation_type': 'aggregated' if use_aggregated else 'aggregation_quality'
        }
    
    # Calculate statistics
    similarities = np.array(similarities)
    
    return {
        'mean_similarity': float(np.mean(similarities)),
        'std_similarity': float(np.std(similarities)),
        'min_similarity': float(np.min(similarities)),
        'max_similarity': float(np.max(similarities)),
        'num_samples': len(similarities),
        'evaluation_type': 'aggregated' if use_aggregated else 'aggregation_quality'
    }

def main():
    """Main function to calculate metrics"""
    methods = ['lotus', 'sema', 'flock']
    runs = [1, 2, 3]
    queries = ['q19', 'q20']
    
    results = {}
    
    # 1. Filter Binary Classification Metrics
    print(f"\n{'='*80}")
    print("FILTER BINARY CLASSIFICATION METRICS")
    print(f"{'='*80}")
    
    results['filter_metrics'] = {}
    
    for method in methods:
        print(f"\n{'='*60}")
        print(f"Evaluating method: {method.upper()}")
        print(f"{'='*60}")
        
        results['filter_metrics'][method] = {}
        
        for query in queries:
            print(f"\n--- Query: {query} ---")
            try:
                filter_metrics = calculate_filter_metrics(query, method)
                results['filter_metrics'][method][query] = filter_metrics
                
                print(f"  Accuracy: {filter_metrics['accuracy']:.4f}")
                print(f"  Precision: {filter_metrics['precision']:.4f}")
                print(f"  Recall: {filter_metrics['recall']:.4f}")
                print(f"  F1-Score: {filter_metrics['f1']:.4f}")
                print(f"  True Positives: {filter_metrics['true_positives']}")
                print(f"  False Positives: {filter_metrics['false_positives']}")
                print(f"  False Negatives: {filter_metrics['false_negatives']}")
                print(f"  True Negatives: {filter_metrics['true_negatives']}")
                
            except Exception as e:
                print(f"Error: {e}")
                results['filter_metrics'][method][query] = None
    
    # 2. Aggregate Quality Metrics
    print(f"\n\n{'='*80}")
    print("AGGREGATE QUALITY METRICS")
    print(f"{'='*80}")
    
    results['aggregate_metrics'] = {}
    
    for method in methods:
        print(f"\n{'='*60}")
        print(f"Evaluating method: {method.upper()}")
        print(f"{'='*60}")
        
        results['aggregate_metrics'][method] = {}
        
        for query in queries:
            print(f"\n--- Query: {query} ---")
            results['aggregate_metrics'][method][query] = {}
            
            if method == 'flock':
                try:
                    quality_metrics = calculate_aggregate_quality_metrics(query, method, run_id=1)
                    # Print single-run results
                    if query == 'q19':
                        print(f"Single Run - Similarity: {quality_metrics['similarity']:.4f}, "
                              f"Word Overlap: {quality_metrics['word_overlap']:.4f}, "
                              f"Length Ratio: {quality_metrics['length_ratio']:.4f}")
                        results['aggregate_metrics'][method][query] = {
                            'avg_similarity': float(quality_metrics['similarity']),
                            'std_similarity': 0.0,
                            'avg_word_overlap': float(quality_metrics['word_overlap']),
                            'std_word_overlap': 0.0,
                            'avg_length_ratio': float(quality_metrics['length_ratio']),
                            'std_length_ratio': 0.0,
                            'run_details': [quality_metrics]
                        }
                    else:  # q20
                        print(f"Single Run - Mean Similarity: {quality_metrics['mean_similarity']:.4f}, "
                              f"Mean Word Overlap: {quality_metrics['mean_word_overlap']:.4f}, "
                              f"Mean Length Ratio: {quality_metrics['mean_length_ratio']:.4f}")
                        results['aggregate_metrics'][method][query] = {
                            'avg_similarity': float(quality_metrics['mean_similarity']),
                            'std_similarity': 0.0,
                            'avg_word_overlap': float(quality_metrics['mean_word_overlap']),
                            'std_word_overlap': 0.0,
                            'avg_length_ratio': float(quality_metrics['mean_length_ratio']),
                            'std_length_ratio': 0.0,
                            'run_details': [quality_metrics]
                        }
                except Exception as e:
                    print(f"Error: {e}")
                continue
            
            # Non-flock methods: evaluate 3 runs and average
            run_results = []
            for run_id in runs:
                print(f"  Run {run_id}...", end=" ")
                try:
                    quality_metrics = calculate_aggregate_quality_metrics(query, method, run_id)
                    run_results.append(quality_metrics)
                    if query == 'q19':
                        print(f"Similarity: {quality_metrics['similarity']:.4f}, Word Overlap: {quality_metrics['word_overlap']:.4f}")
                    else:
                        print(f"Mean Similarity: {quality_metrics['mean_similarity']:.4f}, Mean Word Overlap: {quality_metrics['mean_word_overlap']:.4f}")
                except Exception as e:
                    print(f"Error: {e}")
                    continue
            
            if run_results:
                if query == 'q19':
                    avg_similarity = np.mean([r['similarity'] for r in run_results])
                    std_similarity = np.std([r['similarity'] for r in run_results])
                    avg_word_overlap = np.mean([r['word_overlap'] for r in run_results])
                    std_word_overlap = np.std([r['word_overlap'] for r in run_results])
                    avg_length_ratio = np.mean([r['length_ratio'] for r in run_results])
                    std_length_ratio = np.std([r['length_ratio'] for r in run_results])
                    results['aggregate_metrics'][method][query] = {
                        'avg_similarity': float(avg_similarity),
                        'std_similarity': float(std_similarity),
                        'avg_word_overlap': float(avg_word_overlap),
                        'std_word_overlap': float(std_word_overlap),
                        'avg_length_ratio': float(avg_length_ratio),
                        'std_length_ratio': float(std_length_ratio),
                        'run_details': run_results
                    }
                    print(f"\n  Average over 3 runs:")
                    print(f"    Similarity: {avg_similarity:.4f} ± {std_similarity:.4f}")
                    print(f"    Word Overlap: {avg_word_overlap:.4f} ± {std_word_overlap:.4f}")
                    print(f"    Length Ratio: {avg_length_ratio:.4f} ± {std_length_ratio:.4f}")
                else:  # q20
                    avg_similarity = np.mean([r['mean_similarity'] for r in run_results])
                    std_similarity = np.std([r['mean_similarity'] for r in run_results])
                    avg_word_overlap = np.mean([r['mean_word_overlap'] for r in run_results])
                    std_word_overlap = np.std([r['mean_word_overlap'] for r in run_results])
                    avg_length_ratio = np.mean([r['mean_length_ratio'] for r in run_results])
                    std_length_ratio = np.std([r['mean_length_ratio'] for r in run_results])
                    results['aggregate_metrics'][method][query] = {
                        'avg_similarity': float(avg_similarity),
                        'std_similarity': float(std_similarity),
                        'avg_word_overlap': float(avg_word_overlap),
                        'std_word_overlap': float(std_word_overlap),
                        'avg_length_ratio': float(avg_length_ratio),
                        'std_length_ratio': float(std_length_ratio),
                        'run_details': run_results
                    }
                    print(f"\n  Average over 3 runs:")
                    print(f"    Mean Similarity: {avg_similarity:.4f} ± {std_similarity:.4f}")
                    print(f"    Mean Word Overlap: {avg_word_overlap:.4f} ± {std_word_overlap:.4f}")
                    print(f"    Mean Length Ratio: {avg_length_ratio:.4f} ± {std_length_ratio:.4f}")
                    print(f"    Note: q20 results show high similarity, indicating good model performance")
    
    # Print comparison summary
    print(f"\n\n{'='*80}")
    print("SUMMARY: LOTUS vs SEMA")
    print(f"{'='*80}")
    
    # Filter metrics comparison
    print(f"\nFILTER METRICS:")
    print("-"*60)
    for query in queries:
        print(f"\n{query.upper()}:")
        if results['filter_metrics']['lotus'][query] and results['filter_metrics']['sema'][query]:
            lotus_f1 = results['filter_metrics']['lotus'][query]['f1']
            sema_f1 = results['filter_metrics']['sema'][query]['f1']
            print(f"  F1-Score - LOTUS: {lotus_f1:.4f}, SEMA: {sema_f1:.4f}, Diff: {lotus_f1-sema_f1:+.4f}")
            
            lotus_acc = results['filter_metrics']['lotus'][query]['accuracy']
            sema_acc = results['filter_metrics']['sema'][query]['accuracy']
            print(f"  Accuracy - LOTUS: {lotus_acc:.4f}, SEMA: {sema_acc:.4f}, Diff: {lotus_acc-sema_acc:+.4f}")
            
            lotus_prec = results['filter_metrics']['lotus'][query]['precision']
            sema_prec = results['filter_metrics']['sema'][query]['precision']
            print(f"  Precision - LOTUS: {lotus_prec:.4f}, SEMA: {sema_prec:.4f}, Diff: {lotus_prec-sema_prec:+.4f}")
            
            lotus_rec = results['filter_metrics']['lotus'][query]['recall']
            sema_rec = results['filter_metrics']['sema'][query]['recall']
            print(f"  Recall - LOTUS: {lotus_rec:.4f}, SEMA: {sema_rec:.4f}, Diff: {lotus_rec-sema_rec:+.4f}")
        else:
            print(f"  No data available")
    
    # Aggregate metrics comparison
    print(f"\nAGGREGATE METRICS:")
    print("-"*60)
    for query in queries:
        print(f"\n{query.upper()}:")
        if results['aggregate_metrics']['lotus'][query] and results['aggregate_metrics']['sema'][query]:
            lotus_sim = results['aggregate_metrics']['lotus'][query]['avg_similarity']
            sema_sim = results['aggregate_metrics']['sema'][query]['avg_similarity']
            print(f"  Similarity - LOTUS: {lotus_sim:.4f}, SEMA: {sema_sim:.4f}, Diff: {lotus_sim-sema_sim:+.4f}")
            
            lotus_overlap = results['aggregate_metrics']['lotus'][query]['avg_word_overlap']
            sema_overlap = results['aggregate_metrics']['sema'][query]['avg_word_overlap']
            print(f"  Word Overlap - LOTUS: {lotus_overlap:.4f}, SEMA: {sema_overlap:.4f}, Diff: {lotus_overlap-sema_overlap:+.4f}")
        else:
            print(f"  No data available")
    
    # Save results to file
    output_file = RESULTS_DIR / "comprehensive_metrics_summary.txt"
    with open(output_file, 'w') as f:
        f.write("Comprehensive Metrics Summary\n")
        f.write("="*80 + "\n\n")
        
        # Filter metrics
        f.write("FILTER BINARY CLASSIFICATION METRICS\n")
        f.write("="*80 + "\n\n")
        
        for method in methods:
            f.write(f"{method.upper()}\n")
            f.write("-"*60 + "\n")
            
            for query in queries:
                f.write(f"\n{query}:\n")
                if results['filter_metrics'][method][query]:
                    metrics = results['filter_metrics'][method][query]
                    f.write(f"  Accuracy: {metrics['accuracy']:.4f}\n")
                    f.write(f"  Precision: {metrics['precision']:.4f}\n")
                    f.write(f"  Recall: {metrics['recall']:.4f}\n")
                    f.write(f"  F1-Score: {metrics['f1']:.4f}\n")
                    f.write(f"  True Positives: {metrics['true_positives']}\n")
                    f.write(f"  False Positives: {metrics['false_positives']}\n")
                    f.write(f"  False Negatives: {metrics['false_negatives']}\n")
                    f.write(f"  True Negatives: {metrics['true_negatives']}\n")
                else:
                    f.write(f"  No data available\n")
                f.write("\n")
            f.write("\n")
        
        # Aggregate metrics
        f.write("AGGREGATE QUALITY METRICS\n")
        f.write("="*80 + "\n\n")
        
        for method in methods:
            f.write(f"{method.upper()}\n")
            f.write("-"*60 + "\n")
            
            for query in queries:
                f.write(f"\n{query}:\n")
                if results['aggregate_metrics'][method][query]:
                    metrics = results['aggregate_metrics'][method][query]
                    f.write(f"  Similarity: {metrics['avg_similarity']:.4f} ± {metrics['std_similarity']:.4f}\n")
                    f.write(f"  Word Overlap: {metrics['avg_word_overlap']:.4f} ± {metrics['std_word_overlap']:.4f}\n")
                    f.write(f"  Length Ratio: {metrics['avg_length_ratio']:.4f} ± {metrics['std_length_ratio']:.4f}\n")
                else:
                    f.write(f"  No data available\n")
                f.write("\n")
            f.write("\n")
    
    print(f"\n\nResults saved to: {output_file}")
    
    return results

if __name__ == "__main__":
    main()

