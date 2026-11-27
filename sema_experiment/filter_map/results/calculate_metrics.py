#!/usr/bin/env python3
"""
计算实验结果各项指标的脚本
支持二分类和多分类评估
"""

import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, classification_report
from sklearn.metrics import precision_recall_fscore_support
import os
import re
from collections import Counter
import argparse

def load_csv_data(file_path):
    """加载CSV文件数据"""
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

def calculate_binary_classification_metrics(all_ids, label_ids, pred_ids):
    """
    计算二分类指标
    all_ids: 全集ID列表
    label_ids: 标签ID列表（ground truth）
    pred_ids: 预测ID列表
    """
    # 将ID转换为集合
    all_set = set(all_ids)
    label_set = set(label_ids)
    pred_set = set(pred_ids)
    
    # 构建二分类标签
    # 1表示在label中，0表示不在label中
    y_true = [1 if id in label_set else 0 for id in all_set]
    y_pred = [1 if id in pred_set else 0 for id in all_set]
    
    # 计算指标
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }

def calculate_keyword_extraction_metrics(ground_truth_texts, predicted_texts):
    """
    计算关键词提取的覆盖度和准确度
    适用于q16 - 27b生成label vs 12b预测的评估
    """
    def extract_keywords(text):
        """从文本中提取关键词"""
        if pd.isna(text) or text == '':
            return set()
        # 简单的关键词提取：按逗号分割，去除空格
        keywords = [kw.strip().lower() for kw in str(text).split(',')]
        return set(keywords)
    
    def normalize_keyword(keyword):
        """标准化关键词，处理同义词和变体"""
        # 简单的标准化规则
        keyword = keyword.strip().lower()
        # 处理常见的同义词
        synonyms = {
            'aws': ['amazon web services', 'amazon web service'],
            'javascript': ['js'],
            'html5': ['html'],
            'css3': ['css'],
            'c++': ['cpp', 'cplusplus'],
            'ruby on rails': ['rails', 'ruby on rails'],
            'node.js': ['nodejs', 'node'],
            'angularjs': ['angular'],
            'jquery': ['jq'],
            'mysql': ['sql'],
            'postgresql': ['postgres'],
            'mongodb': ['mongo'],
            'git': ['version control'],
            'devops': ['dev ops'],
            'machine learning': ['ml', 'machine learning'],
            'artificial intelligence': ['ai', 'artificial intelligence']
        }
        
        for standard, variants in synonyms.items():
            if keyword in variants or keyword == standard:
                return standard
        return keyword
    
    def calculate_semantic_similarity(gt_set, pred_set):
        """计算语义相似度（基于关键词重叠和同义词匹配）"""
        if len(gt_set) == 0 and len(pred_set) == 0:
            return 1.0
        
        # 标准化关键词
        gt_normalized = {normalize_keyword(kw) for kw in gt_set}
        pred_normalized = {normalize_keyword(kw) for kw in pred_set}
        
        # 计算精确匹配
        exact_intersection = gt_normalized.intersection(pred_normalized)
        
        # 计算部分匹配（包含关系）
        partial_matches = 0
        for gt_kw in gt_normalized:
            for pred_kw in pred_normalized:
                if gt_kw in pred_kw or pred_kw in gt_kw:
                    partial_matches += 1
                    break
        
        # 计算语义相似度
        if len(gt_normalized) == 0 or len(pred_normalized) == 0:
            return 0.0
        
        exact_score = len(exact_intersection) / max(len(gt_normalized), len(pred_normalized))
        partial_score = partial_matches / max(len(gt_normalized), len(pred_normalized))
        
        return 0.7 * exact_score + 0.3 * partial_score
    
    total_precision = 0
    total_recall = 0
    total_f1 = 0
    total_semantic_similarity = 0
    total_jaccard = 0
    total_dice = 0
    total_keyword_count_diff = 0
    valid_samples = 0
    
    for gt_text, pred_text in zip(ground_truth_texts, predicted_texts):
        gt_keywords = extract_keywords(gt_text)
        pred_keywords = extract_keywords(pred_text)
        
        if len(gt_keywords) == 0 and len(pred_keywords) == 0:
            # 都为空，认为是完全匹配
            total_precision += 1
            total_recall += 1
            total_f1 += 1
            total_semantic_similarity += 1
            total_jaccard += 1
            total_dice += 1
            total_keyword_count_diff += 0
            valid_samples += 1
        elif len(gt_keywords) == 0 or len(pred_keywords) == 0:
            # 其中一个为空
            total_precision += 0
            total_recall += 0
            total_f1 += 0
            total_semantic_similarity += 0
            total_jaccard += 0
            total_dice += 0
            total_keyword_count_diff += abs(len(gt_keywords) - len(pred_keywords))
            valid_samples += 1
        else:
            # 计算交集
            intersection = gt_keywords.intersection(pred_keywords)
            union = gt_keywords.union(pred_keywords)
            
            # 计算precision, recall, f1
            precision = len(intersection) / len(pred_keywords) if len(pred_keywords) > 0 else 0
            recall = len(intersection) / len(gt_keywords) if len(gt_keywords) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            # 计算Jaccard相似度
            jaccard = len(intersection) / len(union) if len(union) > 0 else 0
            
            # 计算Dice系数
            dice = 2 * len(intersection) / (len(gt_keywords) + len(pred_keywords)) if (len(gt_keywords) + len(pred_keywords)) > 0 else 0
            
            # 计算语义相似度
            semantic_sim = calculate_semantic_similarity(gt_keywords, pred_keywords)
            
            # 计算关键词数量差异
            keyword_count_diff = abs(len(gt_keywords) - len(pred_keywords))
            
            total_precision += precision
            total_recall += recall
            total_f1 += f1
            total_semantic_similarity += semantic_sim
            total_jaccard += jaccard
            total_dice += dice
            total_keyword_count_diff += keyword_count_diff
            valid_samples += 1
    
    if valid_samples == 0:
        return {
            'precision': 0, 'recall': 0, 'f1_score': 0, 'coverage': 0,
            'semantic_similarity': 0, 'jaccard_similarity': 0, 'dice_coefficient': 0,
            'avg_keyword_count_diff': 0, 'keyword_extraction_quality': 0
        }
    
    avg_precision = total_precision / valid_samples
    avg_recall = total_recall / valid_samples
    avg_f1 = total_f1 / valid_samples
    avg_semantic_similarity = total_semantic_similarity / valid_samples
    avg_jaccard = total_jaccard / valid_samples
    avg_dice = total_dice / valid_samples
    avg_keyword_count_diff = total_keyword_count_diff / valid_samples
    
    # 计算覆盖度（recall的另一种说法）
    coverage = avg_recall
    
    # 计算综合关键词提取质量分数（结合多个指标）
    keyword_extraction_quality = (
        0.3 * avg_precision + 
        0.3 * avg_recall + 
        0.2 * avg_semantic_similarity + 
        0.1 * avg_jaccard + 
        0.1 * (1 - min(avg_keyword_count_diff / 5, 1))  # 关键词数量差异惩罚
    )
    
    return {
        'precision': avg_precision,
        'recall': avg_recall,
        'f1_score': avg_f1,
        'coverage': coverage,
        'semantic_similarity': avg_semantic_similarity,
        'jaccard_similarity': avg_jaccard,
        'dice_coefficient': avg_dice,
        'avg_keyword_count_diff': avg_keyword_count_diff,
        'keyword_extraction_quality': keyword_extraction_quality
    }

def calculate_classification_metrics(ground_truth_labels, predicted_labels, class_names=None):
    """
    计算分类指标
    适用于q17和q18单标签多分类问题
    """
    # 处理大小写不匹配
    def normalize_label(label):
        if pd.isna(label):
            return 'other'
        return str(label).strip().lower()
    
    gt_normalized = [normalize_label(label) for label in ground_truth_labels]
    pred_normalized = [normalize_label(label) for label in predicted_labels]
    
    # 计算基本指标
    accuracy = accuracy_score(gt_normalized, pred_normalized)
    
    # 计算不同平均方式的precision, recall, f1
    precision_weighted = precision_score(gt_normalized, pred_normalized, average='weighted', zero_division=0)
    recall_weighted = recall_score(gt_normalized, pred_normalized, average='weighted', zero_division=0)
    f1_weighted = f1_score(gt_normalized, pred_normalized, average='weighted', zero_division=0)
    
    precision_macro = precision_score(gt_normalized, pred_normalized, average='macro', zero_division=0)
    recall_macro = recall_score(gt_normalized, pred_normalized, average='macro', zero_division=0)
    f1_macro = f1_score(gt_normalized, pred_normalized, average='macro', zero_division=0)
    
    precision_micro = precision_score(gt_normalized, pred_normalized, average='micro', zero_division=0)
    recall_micro = recall_score(gt_normalized, pred_normalized, average='micro', zero_division=0)
    f1_micro = f1_score(gt_normalized, pred_normalized, average='micro', zero_division=0)
    
    # 计算每个类别的指标
    precision_per_class, recall_per_class, f1_per_class, support = precision_recall_fscore_support(
        gt_normalized, pred_normalized, zero_division=0
    )
    
    # 获取所有类别
    all_classes = sorted(set(gt_normalized + pred_normalized))
    
    class_metrics = {}
    for i, class_name in enumerate(all_classes):
        if i < len(precision_per_class):
            class_metrics[class_name] = {
                'precision': precision_per_class[i],
                'recall': recall_per_class[i],
                'f1_score': f1_per_class[i],
                'support': support[i]
            }
    
    return {
        'accuracy': accuracy,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_micro': precision_micro,
        'recall_micro': recall_micro,
        'f1_micro': f1_micro,
        'class_metrics': class_metrics
    }

def process_query_results(query_name, results_dir, labels_dir, all_dir):
    """处理单个查询的结果"""
    print(f"\n处理查询: {query_name}")
    
    # 定义查询类型
    query_types = {
        'q16': 'keyword_extraction',
        'q17': 'classification',
        'q18': 'classification'
    }
    
    query_type = query_types.get(query_name, 'unknown')
    
    # 加载ground truth数据
    label_file = os.path.join(labels_dir, 'label', f'{query_name}_label.csv')
    all_file = os.path.join(all_dir, 'all', f'{query_name}_all.csv')
    
    label_df = load_csv_data(label_file)
    all_df = load_csv_data(all_file)
    
    if label_df is None or all_df is None:
        print(f"无法加载{query_name}的标签数据")
        return None
    
    # 获取所有ID
    all_ids = all_df['twitter_id'].tolist()
    label_ids = label_df['twitter_id'].tolist()
    
    # 存储三次运行的结果
    binary_metrics_list = []
    task_metrics_list = []
    
    # 判断是否为flock系统（只计算一次，无1/2/3子目录）
    is_flock = os.path.basename(results_dir) == 'flock'

    # 处理结果：flock一次，其它系统三次
    run_ids = [None] if is_flock else ['1', '2', '3']
    for run_id in run_ids:
        result_file = (
            os.path.join(results_dir, f'{query_name}_result.csv')
            if is_flock else os.path.join(results_dir, run_id, f'{query_name}_result.csv')
        )
        
        if not os.path.exists(result_file):
            print(f"结果文件不存在: {result_file}")
            continue
            
        result_df = load_csv_data(result_file)
        if result_df is None:
            continue
            
        # 处理不同的ID列名
        id_column = 'twitter_id' if 'twitter_id' in result_df.columns else 'tweet_id'
        pred_ids = result_df[id_column].tolist()
        
        # 计算二分类指标
        binary_metrics = calculate_binary_classification_metrics(all_ids, label_ids, pred_ids)
        binary_metrics_list.append(binary_metrics)
        
        # 计算任务特定指标
        if query_type == 'keyword_extraction':
            # q16: 关键词提取
            if 'info' in result_df.columns and 'info' in label_df.columns:
                # 统一ID列名
                if 'tweet_id' in result_df.columns:
                    result_df = result_df.rename(columns={'tweet_id': 'twitter_id'})
                # 只处理在label中的ID
                merged_df = pd.merge(result_df, label_df, on='twitter_id', suffixes=('_pred', '_gt'))
                task_metrics = calculate_keyword_extraction_metrics(
                    merged_df['info_gt'].tolist(),
                    merged_df['info_pred'].tolist()
                )
                task_metrics_list.append(task_metrics)
        
        elif query_type == 'classification':
            # q17, q18: 分类
            # 处理q18的特殊列名
            if query_name == 'q18':
                # q18的列名是长字符串，需要重命名
                if len(result_df.columns) >= 2:
                    result_df.columns = ['twitter_id', 'type']
                if len(label_df.columns) >= 2:
                    label_df.columns = ['twitter_id', 'type']
            
            # 处理分类任务：支持type列和info列（lotus q17特殊情况）
            if 'type' in result_df.columns and 'type' in label_df.columns:
                # 正常的type列处理
                if 'tweet_id' in result_df.columns:
                    result_df = result_df.rename(columns={'tweet_id': 'twitter_id'})
                merged_df = pd.merge(result_df, label_df, on='twitter_id', suffixes=('_pred', '_gt'))
                task_metrics = calculate_classification_metrics(
                    merged_df['type_gt'].tolist(),
                    merged_df['type_pred'].tolist()
                )
                task_metrics_list.append(task_metrics)
            elif 'info' in result_df.columns and 'type' in label_df.columns:
                # 处理lotus q17的特殊情况：info列对应type列
                if 'tweet_id' in result_df.columns:
                    result_df = result_df.rename(columns={'tweet_id': 'twitter_id'})
                # 将info列重命名为type列以统一处理
                result_df = result_df.rename(columns={'info': 'type'})
                merged_df = pd.merge(result_df, label_df, on='twitter_id', suffixes=('_pred', '_gt'))
                task_metrics = calculate_classification_metrics(
                    merged_df['type_gt'].tolist(),
                    merged_df['type_pred'].tolist()
                )
                task_metrics_list.append(task_metrics)
    
    # 计算平均指标
    if not binary_metrics_list:
        print(f"没有找到{query_name}的有效结果")
        return None
    
    # 二分类指标平均值
    avg_binary_metrics = {}
    for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
        values = [m[metric] for m in binary_metrics_list if metric in m]
        avg_binary_metrics[metric] = np.mean(values) if values else 0
    
    # 任务特定指标平均值
    avg_task_metrics = {}
    if task_metrics_list:
        if query_type == 'keyword_extraction':
            # q16关键词提取的所有指标
            keyword_metrics = [
                'precision', 'recall', 'f1_score', 'coverage',
                'semantic_similarity', 'jaccard_similarity', 'dice_coefficient',
                'avg_keyword_count_diff', 'keyword_extraction_quality'
            ]
            for metric in keyword_metrics:
                values = [m[metric] for m in task_metrics_list if metric in m]
                avg_task_metrics[metric] = np.mean(values) if values else 0
        elif query_type == 'classification':
            # q17, q18分类的所有指标
            classification_metrics = [
                'accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted',
                'precision_macro', 'recall_macro', 'f1_macro',
                'precision_micro', 'recall_micro', 'f1_micro'
            ]
            for metric in classification_metrics:
                values = [m[metric] for m in task_metrics_list if metric in m]
                avg_task_metrics[metric] = np.mean(values) if values else 0
    
    return {
        'query_name': query_name,
        'query_type': query_type,
        'binary_metrics': avg_binary_metrics,
        'task_metrics': avg_task_metrics,
        'runs_processed': len(binary_metrics_list)
    }

def main():
    parser = argparse.ArgumentParser(description='计算实验结果指标')
    parser.add_argument('--results_dir', default='results', help='结果目录')
    parser.add_argument('--labels_dir', default='../labels', help='标签目录')
    parser.add_argument('--output_file', default='evaluation_results.csv', help='输出文件')
    
    args = parser.parse_args()
    
    # 定义查询列表
    queries = ['q16', 'q17', 'q18']
    
    # 定义系统列表
    systems = ['lotus', 'sema', 'flock']
    
    all_results = []
    
    for system in systems:
        print(f"\n{'='*50}")
        print(f"处理系统: {system}")
        print(f"{'='*50}")
        
        results_dir = system
        labels_dir = args.labels_dir
        
        for query in queries:
            result = process_query_results(query, results_dir, labels_dir, args.labels_dir)
            if result:
                result['system'] = system
                all_results.append(result)
    
    # 保存结果
    if all_results:
        # 创建结果DataFrame
        results_data = []
        for result in all_results:
            row = {
                'system': result['system'],
                'query': result['query_name'],
                'query_type': result['query_type'],
                'runs_processed': result['runs_processed']
            }
            
            # 添加二分类指标
            for metric, value in result['binary_metrics'].items():
                row[f'binary_{metric}'] = value
            
            # 添加任务特定指标
            for metric, value in result['task_metrics'].items():
                row[f'task_{metric}'] = value
            
            results_data.append(row)
        
        df_results = pd.DataFrame(results_data)
        df_results.to_csv(args.output_file, index=False)
        
        print(f"\n{'='*50}")
        print("评估结果已保存到:", args.output_file)
        print(f"{'='*50}")
        
        # 打印结果摘要
        print("\n结果摘要:")
        print(df_results.to_string(index=False))
        
        # 打印详细结果
        print(f"\n{'='*50}")
        print("详细结果:")
        print(f"{'='*50}")
        
        for result in all_results:
            print(f"\n系统: {result['system']}, 查询: {result['query_name']} ({result['query_type']})")
            print(f"处理运行次数: {result['runs_processed']}")
            
            print("\n二分类指标:")
            for metric, value in result['binary_metrics'].items():
                print(f"  {metric}: {value:.4f}")
            
            print("\n任务特定指标:")
            for metric, value in result['task_metrics'].items():
                print(f"  {metric}: {value:.4f}")
    else:
        print("没有找到任何有效结果")

if __name__ == "__main__":
    main()
