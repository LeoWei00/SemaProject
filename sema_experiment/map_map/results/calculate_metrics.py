#!/usr/bin/env python3
"""
计算分类任务指标脚本
- q14: 单分类问题
- q15: 多分类问题 (需要计算macro和micro指标)
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    hamming_loss, jaccard_score, classification_report,
    multilabel_confusion_matrix, roc_auc_score
)
import os
import glob
import re
from pathlib import Path

# 定义类别列表 (小写)
Q14_CATEGORIES = ['sci-fi', 'crime', 'thriller', 'romance', 'drama', 'horror', 
                  'comedy', 'war', 'fantasy', 'family', 'animation', 'biography', 'other']

Q15_CATEGORIES = ['character', 'self', 'society', 'nature', 'technology', 
                  'machine', 'supernatural', 'fate', 'other']

def parse_multilabel(text, predefined_categories=None):
    """解析多标签文本，返回标签列表"""
    if pd.isna(text) or text == '' or str(text).strip() == '':
        return []
    
    # 转换为字符串并清理
    text = str(text).strip()
    
    # 移除各种引号
    text = text.strip('"').strip("'").strip('`')
    
    # 如果整个文本被引号包围，去掉外层引号
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    elif text.startswith("'") and text.endswith("'"):
        text = text[1:-1]
    
    # 处理换行符，替换为逗号
    text = text.replace('\n', ',').replace('\r', ',')
    
    # 分割标签
    if ',' in text:
        labels = [label.strip().strip('"').strip("'") for label in text.split(',')]
    else:
        labels = [text.strip().strip('"').strip("'")]
    
    # 对每个标签进行清理（类似单标签的清理逻辑，但保留所有类别）
    def clean_multilabel_item(label_text):
        if not label_text or label_text == 'None' or label_text == 'null' or label_text == '':
            return ''
        
        # 去除无效字符和空白字符
        cleaned = re.sub(r'[^\w\s-]', '', label_text)  # 只保留字母、数字、空格和连字符
        cleaned = re.sub(r'\s+', ' ', cleaned)  # 将多个空白字符替换为单个空格
        cleaned = cleaned.strip()
        
        # 转换为小写
        cleaned = cleaned.lower()
        
        return cleaned
    
    # 清理所有标签
    labels = [clean_multilabel_item(label) for label in labels]
    
    # 过滤空字符串
    labels = [label for label in labels if label and label != '']
    
    # 如果提供了预定义类别，进行模糊匹配
    if predefined_categories:
        matched_labels = []
        unmatched_labels = []
        for label in labels:
            matched = fuzzy_match_label(label, predefined_categories)
            if matched:
                matched_labels.append(matched)
            else:
                unmatched_labels.append(label)
        
        # 打印未匹配的标签
        if unmatched_labels:
            print(f"    多标签中未匹配的标签: {sorted(list(set(unmatched_labels)))}")
        
        return matched_labels
    
    return labels

def fuzzy_match_label(label, predefined_categories):
    """使用模糊匹配将标签映射到预定义类别"""
    label = label.strip()
    
    # 直接匹配
    if label in predefined_categories:
        return label
    
    # 转换为小写进行匹配
    label_lower = label.lower()
    for category in predefined_categories:
        if label_lower == category.lower():
            return category
    
    # 如果标签包含多个单词，尝试按空白字符分割匹配
    if ' ' in label_lower:
        words = label_lower.split()
        for word in words:
            word = word.strip()
            if word in predefined_categories:
                return word
            # 对每个单词进行部分匹配
            for category in predefined_categories:
                if category.lower() in word or word in category.lower():
                    return category
    
    # 部分匹配 - 检查预定义类别是否包含在标签中
    for category in predefined_categories:
        if category.lower() in label_lower:
            return category
    
    # 反向匹配 - 检查标签是否包含在预定义类别中
    for category in predefined_categories:
        if label_lower in category.lower():
            return category
    
    # 特殊映射规则
    special_mappings = {
        'character': 'Character',
        'self': 'Self', 
        'society': 'Society',
        'nature': 'Nature',
        'technology': 'Technology',
        'machine': 'Machine',
        'supernatural': 'Supernatural',
        'fate': 'Fate',
        'other': 'Other'
    }
    
    for key, value in special_mappings.items():
        if key in label_lower:
            return value
    
    # 如果都不匹配，返回None（表示无法映射）
    return None

def calculate_multilabel_metrics(y_true, y_pred, predefined_labels=None):
    """计算多标签分类的macro和micro指标"""
    # 使用预定义标签或从数据中获取
    if predefined_labels:
        all_labels = predefined_labels
    else:
        # 获取所有唯一标签
        all_labels = set()
        for labels in y_true + y_pred:
            all_labels.update(labels)
        all_labels = sorted(list(all_labels))
    
    # 转换为二进制矩阵
    def labels_to_binary(labels_list):
        return [1 if label in labels_list else 0 for label in all_labels]
    
    y_true_binary = [labels_to_binary(labels) for labels in y_true]
    y_pred_binary = [labels_to_binary(labels) for labels in y_pred]
    
    y_true_binary = np.array(y_true_binary)
    y_pred_binary = np.array(y_pred_binary)
    
    # 计算macro指标 (每个标签单独计算，然后平均)
    macro_precision = precision_score(y_true_binary, y_pred_binary, average='macro', zero_division=0)
    macro_recall = recall_score(y_true_binary, y_pred_binary, average='macro', zero_division=0)
    macro_f1 = f1_score(y_true_binary, y_pred_binary, average='macro', zero_division=0)
    
    # 计算micro指标 (所有标签合并计算)
    micro_precision = precision_score(y_true_binary, y_pred_binary, average='micro', zero_division=0)
    micro_recall = recall_score(y_true_binary, y_pred_binary, average='micro', zero_division=0)
    micro_f1 = f1_score(y_true_binary, y_pred_binary, average='micro', zero_division=0)
    
    # 计算macro accuracy (每个标签单独计算准确率，然后平均)
    macro_accuracy = 0
    valid_labels = 0
    for i in range(len(all_labels)):
        true_label = y_true_binary[:, i]
        pred_label = y_pred_binary[:, i]
        if len(np.unique(true_label)) > 1 or len(np.unique(pred_label)) > 1:  # 确保标签存在
            label_accuracy = accuracy_score(true_label, pred_label)
            macro_accuracy += label_accuracy
            valid_labels += 1
    
    if valid_labels > 0:
        macro_accuracy = macro_accuracy / valid_labels
    else:
        macro_accuracy = 0
    
    # 计算micro accuracy (所有标签合并计算准确率)
    # 对于多标签分类，micro accuracy应该是所有标签的准确率平均值
    micro_accuracy = 0
    total_predictions = 0
    correct_predictions = 0
    
    for i in range(len(all_labels)):
        true_label = y_true_binary[:, i]
        pred_label = y_pred_binary[:, i]
        total_predictions += len(true_label)
        correct_predictions += (true_label == pred_label).sum()
    
    if total_predictions > 0:
        micro_accuracy = correct_predictions / total_predictions
    else:
        micro_accuracy = 0
    
    # 计算子集准确率 (完全匹配)
    subset_accuracy = accuracy_score(y_true_binary, y_pred_binary)
    
    # 计算Hamming Loss (汉明损失)
    hamming_loss_score = hamming_loss(y_true_binary, y_pred_binary)
    
    # 计算Jaccard Score (杰卡德指数)
    jaccard_macro = jaccard_score(y_true_binary, y_pred_binary, average='macro', zero_division=0)
    jaccard_micro = jaccard_score(y_true_binary, y_pred_binary, average='micro', zero_division=0)
    jaccard_samples = jaccard_score(y_true_binary, y_pred_binary, average='samples', zero_division=0)
    
    # 计算每个标签的样本数统计
    label_counts_true = np.sum(y_true_binary, axis=0)
    label_counts_pred = np.sum(y_pred_binary, axis=0)
    
    # 计算标签覆盖率 (预测的标签数 / 真实标签数)
    total_true_labels = np.sum(y_true_binary)
    total_pred_labels = np.sum(y_pred_binary)
    label_coverage = total_pred_labels / total_true_labels if total_true_labels > 0 else 0
    
    # 计算平均每个样本的标签数
    avg_labels_per_sample_true = np.mean(np.sum(y_true_binary, axis=1))
    avg_labels_per_sample_pred = np.mean(np.sum(y_pred_binary, axis=1))
    
    # 计算标签分布统计
    unique_labels_true = len(np.unique(y_true_binary, axis=0))
    unique_labels_pred = len(np.unique(y_pred_binary, axis=0))
    
    return {
        'macro_accuracy': macro_accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'micro_accuracy': micro_accuracy,
        'micro_precision': micro_precision,
        'micro_recall': micro_recall,
        'micro_f1': micro_f1,
        'subset_accuracy': subset_accuracy,
        'hamming_loss': hamming_loss_score,
        'jaccard_macro': jaccard_macro,
        'jaccard_micro': jaccard_micro,
        'jaccard_samples': jaccard_samples,
        'label_coverage': label_coverage,
        'avg_labels_per_sample_true': avg_labels_per_sample_true,
        'avg_labels_per_sample_pred': avg_labels_per_sample_pred,
        'unique_label_combinations_true': unique_labels_true,
        'unique_label_combinations_pred': unique_labels_pred,
        'total_labels_true': total_true_labels,
        'total_labels_pred': total_pred_labels,
        'all_labels': all_labels
    }

def calculate_singlelabel_metrics(y_true, y_pred, predefined_labels=None):
    """计算单标签分类指标"""
    accuracy = accuracy_score(y_true, y_pred)
    
    # 仅计算 weighted 平均的 precision/recall/f1
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # 如果提供了预定义标签，确保所有标签都在其中
    if predefined_labels:
        # 过滤掉不在预定义列表中的标签
        valid_indices = [i for i, label in enumerate(y_true) if label in predefined_labels]
        if len(valid_indices) < len(y_true):
            # 找出无效标签
            invalid_labels = set()
            for i, label in enumerate(y_true):
                if label not in predefined_labels:
                    invalid_labels.add(label)
            
            print(f"警告: 发现 {len(y_true) - len(valid_indices)} 个不在预定义类别中的标签")
            print(f"无效标签: {sorted(list(invalid_labels))}")
            
            y_true_filtered = [y_true[i] for i in valid_indices]
            y_pred_filtered = [y_pred[i] for i in valid_indices]
            
            if len(y_true_filtered) > 0:
                accuracy = accuracy_score(y_true_filtered, y_pred_filtered)
                precision_weighted = precision_score(y_true_filtered, y_pred_filtered, average='weighted', zero_division=0)
                recall_weighted = recall_score(y_true_filtered, y_pred_filtered, average='weighted', zero_division=0)
                f1_weighted = f1_score(y_true_filtered, y_pred_filtered, average='weighted', zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision_weighted,
        'recall': recall_weighted,
        'f1_score': f1_weighted
    }

def process_single_run(experiment_name, run_id, base_path, task):
    """处理单个运行的结果"""
    results = {}
    
    if task == 'q14':
        # 处理q14 (单分类)
        try:
            # 读取标签和预测结果
            label_file = os.path.join(base_path, 'labels', 'q14_label.csv')
            result_file = os.path.join(base_path, 'results', experiment_name, str(run_id), 'q14_result.csv')
            
            if os.path.exists(label_file) and os.path.exists(result_file):
                labels_df = pd.read_csv(label_file)
                results_df = pd.read_csv(result_file)
                
                # 基于movie_id进行匹配
                merged_df = pd.merge(labels_df, results_df, on='movie_id', how='inner', suffixes=('_true', '_pred'))
                
                if len(merged_df) == 0:
                    print(f"    运行 {run_id}: 没有找到匹配的movie_id")
                    return results
                
                y_true_raw = merged_df['category_true'].tolist()
                y_pred_raw = merged_df['category_pred'].tolist()
                
                # 清理单标签数据，如果存在多个类只取第一个
                def clean_single_label(text):
                    if pd.isna(text) or text == '':
                        return ''
                    
                    # 转换为字符串并去除各种引号
                    text = str(text).strip().strip('"').strip("'").strip('`').strip()
                    
                    # 如果包含逗号，说明有多个类，只取第一个
                    if ',' in text:
                        text = text.split(',')[0].strip().strip('"').strip("'")
                    
                    # 去除无效字符和空白字符
                    text = re.sub(r'[^\w\s-]', '', text)  # 只保留字母、数字、空格和连字符
                    text = re.sub(r'\s+', ' ', text)  # 将多个空白字符替换为单个空格
                    text = text.strip()
                    
                    # 转换为小写
                    text = text.lower()
                    
                    # 尝试多单词分割匹配
                    if ' ' in text:
                        words = text.split()
                        for word in words:
                            word = word.strip()
                            if word in Q14_CATEGORIES:
                                return word
                            # 对每个单词进行部分匹配
                            for category in Q14_CATEGORIES:
                                if category in word or word in category:
                                    return category
                    
                    return text
                
                y_true = [clean_single_label(t) for t in y_true_raw]
                y_pred = [clean_single_label(p) for p in y_pred_raw]
                
                # 过滤空值
                valid_indices = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) 
                               if t != '' and p != '' and t != 'None' and p != 'None']
                y_true = [y_true[i] for i in valid_indices]
                y_pred = [y_pred[i] for i in valid_indices]
                
                # 计算指标
                metrics = calculate_singlelabel_metrics(y_true, y_pred, Q14_CATEGORIES)
                results = metrics
                print(f"    运行 {run_id}: 完成 ({len(y_true)} 样本)")
                
            else:
                print(f"    运行 {run_id}: 文件不存在")
                
        except Exception as e:
            print(f"    运行 {run_id}: 错误 - {e}")
    
    elif task == 'q15':
        # 处理q15 (多分类)
        try:
            # 读取标签和预测结果
            label_file = os.path.join(base_path, 'labels', 'q15_label.csv')
            result_file = os.path.join(base_path, 'results', experiment_name, str(run_id), 'q15_result.csv')
            
            if os.path.exists(label_file) and os.path.exists(result_file):
                labels_df = pd.read_csv(label_file)
                results_df = pd.read_csv(result_file)
                
                # 基于movie_id进行匹配
                merged_df = pd.merge(labels_df, results_df, on='movie_id', how='inner', suffixes=('_true', '_pred'))
                
                if len(merged_df) == 0:
                    print(f"    运行 {run_id}: 没有找到匹配的movie_id")
                    return results
                
                y_true_raw = merged_df['categories_true'].tolist()
                y_pred_raw = merged_df['categories_pred'].tolist()
                
                # 解析多标签
                y_true = [parse_multilabel(text, Q15_CATEGORIES) for text in y_true_raw]
                y_pred = [parse_multilabel(text, Q15_CATEGORIES) for text in y_pred_raw]
                
                # 过滤空标签
                valid_indices = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) 
                               if len(t) > 0 and len(p) > 0]
                y_true = [y_true[i] for i in valid_indices]
                y_pred = [y_pred[i] for i in valid_indices]
                
                # 计算指标
                metrics = calculate_multilabel_metrics(y_true, y_pred, Q15_CATEGORIES)
                results = metrics
                print(f"    运行 {run_id}: 完成 ({len(y_true)} 样本)")
                
            else:
                print(f"    运行 {run_id}: 文件不存在")
                
        except Exception as e:
            print(f"    运行 {run_id}: 错误 - {e}")
    
    return results

def calculate_average_metrics(metrics_list):
    """计算多个运行结果的平均值"""
    if not metrics_list:
        return {}
    
    # 过滤掉空结果
    valid_metrics = [m for m in metrics_list if m]
    if not valid_metrics:
        return {}
    
    # 获取所有指标键
    all_keys = set()
    for metrics in valid_metrics:
        all_keys.update(metrics.keys())
    
    # 计算平均值
    averaged = {}
    for key in all_keys:
        values = [m[key] for m in valid_metrics if key in m]
        if values:
            # 只对数值类型计算平均值，字符串类型取第一个值
            if isinstance(values[0], (int, float, np.number)):
                averaged[key] = np.mean(values)
            else:
                # 对于非数值类型（如all_labels），取第一个值
                averaged[key] = values[0]
    
    return averaged

def process_experiment(experiment_name, base_path):
    """处理单个实验的结果，计算1、2、3三个运行的平均值"""
    print(f"处理实验: {experiment_name}")
    
    results = {}
    
    # 处理q14 (单分类)
    print(f"  Q14 单分类...")
    q14_metrics_list = []
    for run_id in [1, 2, 3]:
        run_metrics = process_single_run(experiment_name, run_id, base_path, 'q14')
        if run_metrics:
            q14_metrics_list.append(run_metrics)
    
    if q14_metrics_list:
        results['q14'] = calculate_average_metrics(q14_metrics_list)
        print(f"    Q14 平均结果: 准确率 {results['q14']['accuracy']:.4f}, Precision {results['q14']['precision']:.4f}, Recall {results['q14']['recall']:.4f}, F1 {results['q14']['f1_score']:.4f}")
    
    # 处理q15 (多分类)
    print(f"  Q15 多分类...")
    q15_metrics_list = []
    for run_id in [1, 2, 3]:
        run_metrics = process_single_run(experiment_name, run_id, base_path, 'q15')
        if run_metrics:
            q15_metrics_list.append(run_metrics)
    
    if q15_metrics_list:
        results['q15'] = calculate_average_metrics(q15_metrics_list)
        print(f"    Q15 平均结果: 子集准确率 {results['q15']['subset_accuracy']:.4f}, Macro F1 {results['q15']['macro_f1']:.4f}, Micro F1 {results['q15']['micro_f1']:.4f}")
        print(f"      Hamming Loss: {results['q15']['hamming_loss']:.4f}, Jaccard Macro: {results['q15']['jaccard_macro']:.4f}, Jaccard Micro: {results['q15']['jaccard_micro']:.4f}")
        print(f"      标签覆盖率: {results['q15']['label_coverage']:.4f}, 平均标签数(真/预): {results['q15']['avg_labels_per_sample_true']:.2f}/{results['q15']['avg_labels_per_sample_pred']:.2f}")
    
    return results

def process_flock_experiment(base_path):
    """处理 flock 结果目录（不取平均，只计算单个文件）"""
    experiment_name = 'flock'
    print(f"处理实验: {experiment_name}")

    results = {}

    # 处理q14 (单分类)
    print(f"  Q14 单分类...")
    try:
        label_file = os.path.join(base_path, 'labels', 'q14_label.csv')
        result_file = os.path.join(base_path, 'results', experiment_name, 'q14_result.csv')

        if os.path.exists(label_file) and os.path.exists(result_file):
            labels_df = pd.read_csv(label_file)
            results_df = pd.read_csv(result_file)

            merged_df = pd.merge(labels_df, results_df, on='movie_id', how='inner', suffixes=('_true', '_pred'))
            if len(merged_df) == 0:
                print("    没有找到匹配的movie_id")
            else:
                y_true_raw = merged_df['category_true'].tolist()
                y_pred_raw = merged_df['category_pred'].tolist()

                def clean_single_label(text):
                    if pd.isna(text) or text == '':
                        return ''
                    text = str(text).strip().strip('"').strip("'").strip('`').strip()
                    if ',' in text:
                        text = text.split(',')[0].strip().strip('"').strip("'")
                    text = re.sub(r'[^\w\s-]', '', text)
                    text = re.sub(r'\s+', ' ', text)
                    text = text.strip()
                    text = text.lower()
                    if ' ' in text:
                        words = text.split()
                        for word in words:
                            word = word.strip()
                            if word in Q14_CATEGORIES:
                                return word
                            for category in Q14_CATEGORIES:
                                if category in word or word in category:
                                    return category
                    return text

                y_true = [clean_single_label(t) for t in y_true_raw]
                y_pred = [clean_single_label(p) for p in y_pred_raw]
                valid_indices = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) if t != '' and p != '' and t != 'None' and p != 'None']
                y_true = [y_true[i] for i in valid_indices]
                y_pred = [y_pred[i] for i in valid_indices]

                metrics = calculate_singlelabel_metrics(y_true, y_pred, Q14_CATEGORIES)
                results['q14'] = metrics
                print(f"    完成 ({len(y_true)} 样本)")
        else:
            print("    文件不存在")
    except Exception as e:
        print(f"    错误 - {e}")

    # 处理q15 (多分类)
    print(f"  Q15 多分类...")
    try:
        label_file = os.path.join(base_path, 'labels', 'q15_label.csv')
        result_file = os.path.join(base_path, 'results', experiment_name, 'q15_result.csv')

        if os.path.exists(label_file) and os.path.exists(result_file):
            labels_df = pd.read_csv(label_file)
            results_df = pd.read_csv(result_file)

            merged_df = pd.merge(labels_df, results_df, on='movie_id', how='inner', suffixes=('_true', '_pred'))
            if len(merged_df) == 0:
                print("    没有找到匹配的movie_id")
            else:
                y_true_raw = merged_df['categories_true'].tolist()
                y_pred_raw = merged_df['categories_pred'].tolist()

                y_true = [parse_multilabel(text, Q15_CATEGORIES) for text in y_true_raw]
                y_pred = [parse_multilabel(text, Q15_CATEGORIES) for text in y_pred_raw]

                valid_indices = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) if len(t) > 0 and len(p) > 0]
                y_true = [y_true[i] for i in valid_indices]
                y_pred = [y_pred[i] for i in valid_indices]

                metrics = calculate_multilabel_metrics(y_true, y_pred, Q15_CATEGORIES)
                results['q15'] = metrics
                print(f"    完成 ({len(y_true)} 样本)")
        else:
            print("    文件不存在")
    except Exception as e:
        print(f"    错误 - {e}")

    # 打印概要
    if 'q14' in results:
        q14 = results['q14']
        print(f"    Q14 结果: 准确率 {q14['accuracy']:.4f}, Precision {q14['precision']:.4f}, Recall {q14['recall']:.4f}, F1 {q14['f1_score']:.4f}")
    if 'q15' in results:
        q15 = results['q15']
        print(f"    Q15 结果: 子集准确率 {q15['subset_accuracy']:.4f}, Macro F1 {q15['macro_f1']:.4f}, Micro F1 {q15['micro_f1']:.4f}")
        print(f"      Hamming Loss: {q15['hamming_loss']:.4f}, Jaccard Macro: {q15['jaccard_macro']:.4f}, Jaccard Micro: {q15['jaccard_micro']:.4f}")
        print(f"      标签覆盖率: {q15['label_coverage']:.4f}, 平均标签数(真/预): {q15['avg_labels_per_sample_true']:.2f}/{q15['avg_labels_per_sample_pred']:.2f}")

    return results

def main():
    """主函数"""
    base_path = "/home/qikangkang/DuckDB-S/sema_experiment/map_map"
    
    print("开始计算分类任务指标...")
    
    # 处理lotus和sema两个实验，以及flock（不取平均）
    experiments = ['lotus', 'sema']
    all_results = {}
    
    for exp in experiments:
        all_results[exp] = process_experiment(exp, base_path)
    
    # 处理 flock（不取平均）
    flock_results = process_flock_experiment(base_path)

    # 生成汇总报告
    print(f"\n{'='*60}")
    print("最终结果汇总")
    print(f"{'='*60}")
    
    for exp in experiments:
        print(f"\n{exp.upper()}:")
        
        if 'q14' in all_results[exp]:
            q14 = all_results[exp]['q14']
            print(f"  Q14 (单分类) - 准确率: {q14['accuracy']:.4f}, Precision: {q14['precision']:.4f}, Recall: {q14['recall']:.4f}, F1: {q14['f1_score']:.4f}")
        
        if 'q15' in all_results[exp]:
            q15 = all_results[exp]['q15']
            print(f"  Q15 (多分类) - 子集准确率: {q15['subset_accuracy']:.4f}, Macro F1: {q15['macro_f1']:.4f}, Micro F1: {q15['micro_f1']:.4f}")
            print(f"    Hamming Loss: {q15['hamming_loss']:.4f}, Jaccard Macro: {q15['jaccard_macro']:.4f}, Jaccard Micro: {q15['jaccard_micro']:.4f}")
            print(f"    标签覆盖率: {q15['label_coverage']:.4f}, 平均标签数(真/预): {q15['avg_labels_per_sample_true']:.2f}/{q15['avg_labels_per_sample_pred']:.2f}")

    # flock 汇总
    print(f"\nFLOCK:")
    if 'q14' in flock_results:
        q14 = flock_results['q14']
        print(f"  Q14 (单分类) - 准确率: {q14['accuracy']:.4f}, Precision: {q14['precision']:.4f}, Recall: {q14['recall']:.4f}, F1: {q14['f1_score']:.4f}")
    if 'q15' in flock_results:
        q15 = flock_results['q15']
        print(f"  Q15 (多分类) - 子集准确率: {q15['subset_accuracy']:.4f}, Macro F1: {q15['macro_f1']:.4f}, Micro F1: {q15['micro_f1']:.4f}")
        print(f"    Hamming Loss: {q15['hamming_loss']:.4f}, Jaccard Macro: {q15['jaccard_macro']:.4f}, Jaccard Micro: {q15['jaccard_micro']:.4f}")
        print(f"    标签覆盖率: {q15['label_coverage']:.4f}, 平均标签数(真/预): {q15['avg_labels_per_sample_true']:.2f}/{q15['avg_labels_per_sample_pred']:.2f}")
    
    # 保存结果到CSV
    try:
        summary_data = []
        for exp in experiments:
            if 'q14' in all_results[exp]:
                q14 = all_results[exp]['q14']
                summary_data.append({
                    'experiment': exp,
                    'task': 'q14',
                    'accuracy': q14['accuracy'],
                    'precision': q14['precision'],
                    'recall': q14['recall'],
                    'f1_score': q14['f1_score']
                })
            
            if 'q15' in all_results[exp]:
                q15 = all_results[exp]['q15']
                summary_data.append({
                    'experiment': exp,
                    'task': 'q15',
                    'subset_accuracy': q15['subset_accuracy'],
                    'macro_accuracy': q15['macro_accuracy'],
                    'macro_precision': q15['macro_precision'],
                    'macro_recall': q15['macro_recall'],
                    'macro_f1': q15['macro_f1'],
                    'micro_accuracy': q15['micro_accuracy'],
                    'micro_precision': q15['micro_precision'],
                    'micro_recall': q15['micro_recall'],
                    'micro_f1': q15['micro_f1'],
                    'hamming_loss': q15['hamming_loss'],
                    'jaccard_macro': q15['jaccard_macro'],
                    'jaccard_micro': q15['jaccard_micro'],
                    'jaccard_samples': q15['jaccard_samples'],
                    'label_coverage': q15['label_coverage'],
                    'avg_labels_per_sample_true': q15['avg_labels_per_sample_true'],
                    'avg_labels_per_sample_pred': q15['avg_labels_per_sample_pred'],
                    'unique_label_combinations_true': q15['unique_label_combinations_true'],
                    'unique_label_combinations_pred': q15['unique_label_combinations_pred'],
                    'total_labels_true': q15['total_labels_true'],
                    'total_labels_pred': q15['total_labels_pred']
                })

        # 追加 flock 结果（不取平均）
        if 'q14' in flock_results:
            q14 = flock_results['q14']
            summary_data.append({
                'experiment': 'flock',
                'task': 'q14',
                'accuracy': q14['accuracy'],
                'precision': q14['precision'],
                'recall': q14['recall'],
                'f1_score': q14['f1_score']
            })

        if 'q15' in flock_results:
            q15 = flock_results['q15']
            summary_data.append({
                'experiment': 'flock',
                'task': 'q15',
                'subset_accuracy': q15['subset_accuracy'],
                'macro_accuracy': q15['macro_accuracy'],
                'macro_precision': q15['macro_precision'],
                'macro_recall': q15['macro_recall'],
                'macro_f1': q15['macro_f1'],
                'micro_accuracy': q15['micro_accuracy'],
                'micro_precision': q15['micro_precision'],
                'micro_recall': q15['micro_recall'],
                'micro_f1': q15['micro_f1'],
                'hamming_loss': q15['hamming_loss'],
                'jaccard_macro': q15['jaccard_macro'],
                'jaccard_micro': q15['jaccard_micro'],
                'jaccard_samples': q15['jaccard_samples'],
                'label_coverage': q15['label_coverage'],
                'avg_labels_per_sample_true': q15['avg_labels_per_sample_true'],
                'avg_labels_per_sample_pred': q15['avg_labels_per_sample_pred'],
                'unique_label_combinations_true': q15['unique_label_combinations_true'],
                'unique_label_combinations_pred': q15['unique_label_combinations_pred'],
                'total_labels_true': q15['total_labels_true'],
                'total_labels_pred': q15['total_labels_pred']
            })
        
        summary_df = pd.DataFrame(summary_data)
        output_file = os.path.join(base_path, 'metrics_summary.csv')
        summary_df.to_csv(output_file, index=False)
        print(f"\n结果已保存到: {output_file}")
        
    except Exception as e:
        print(f"保存结果时出错: {e}")

if __name__ == "__main__":
    main()