#!/usr/bin/env python3
"""
计算single_operators实验的指标脚本
- q1, q3, q5: 二分类任务 (基于ID匹配)
- q2, q4: 三分类任务 (基于类别预测)
- sema: 计算三次运行的平均值
- lotus: 只计算一次
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def load_csv_ids(file_path, id_column=None):
    """加载CSV文件中的ID列"""
    try:
        df = pd.read_csv(file_path)
        
        # 自动检测ID列名
        if id_column is None:
            possible_id_columns = ['id', 'iucr_no', 'inspection_id', 'coin_id', 'user_review_rowid', 'user_review_id', 'twitter_id', 'movie_id']
            for col in possible_id_columns:
                if col in df.columns:
                    id_column = col
                    break
        
        if id_column is None or id_column not in df.columns:
            print(f"Warning: 无法找到ID列在文件 {file_path}")
            return set()
        
        return set(df[id_column].dropna().astype(str))
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return set()

def load_csv_labels(file_path, label_column=None):
    """加载CSV文件中的标签列"""
    try:
        df = pd.read_csv(file_path)
        
        # 自动检测标签列名
        if label_column is None:
            possible_label_columns = ['predicted_category', 'predicated_category', 'ground_truth', 'category']
            for col in possible_label_columns:
                if col in df.columns:
                    label_column = col
                    break
        
        if label_column is None or label_column not in df.columns:
            print(f"Warning: 无法找到标签列在文件 {file_path}")
            return []
        
        # 清理标签数据
        labels = df[label_column].dropna().astype(str).tolist()
        # 移除引号和多余空格
        labels = [label.strip().strip('"').strip("'") for label in labels]
        return labels
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return []

def calculate_binary_metrics(y_true, y_pred, all_ids):
    """计算二分类指标 (基于ID匹配)"""
    # 将ID转换为二进制标签
    y_true_binary = np.array([1 if str(id_val) in y_true else 0 for id_val in all_ids])
    y_pred_binary = np.array([1 if str(id_val) in y_pred else 0 for id_val in all_ids])
    
    if len(set(y_true_binary)) == 1 and len(set(y_pred_binary)) == 1:
        # 如果所有标签都相同，返回特殊值
        if y_true_binary[0] == y_pred_binary[0]:
            return 1.0, 1.0, 1.0, 1.0  # 完全匹配
        else:
            return 0.0, 0.0, 0.0, 0.0  # 完全不匹配
    
    try:
        # 计算准确率
        acc = np.mean(y_true_binary == y_pred_binary)
        
        # 计算混淆矩阵元素
        tp = np.sum((y_true_binary == 1) & (y_pred_binary == 1))  # True Positive
        fp = np.sum((y_true_binary == 0) & (y_pred_binary == 1))  # False Positive
        fn = np.sum((y_true_binary == 1) & (y_pred_binary == 0))  # False Negative
        tn = np.sum((y_true_binary == 0) & (y_pred_binary == 0))  # True Negative
        
        # 计算精确率
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # 计算召回率
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # 计算F1分数
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return acc, precision, recall, f1
    except Exception as e:
        print(f"Error calculating binary metrics: {e}")
        return 0.0, 0.0, 0.0, 0.0

def calculate_multiclass_metrics(y_true, y_pred):
    """计算多分类指标"""
    try:
        # 清理标签数据
        y_true_clean = [str(label).strip().strip('"').strip("'") for label in y_true]
        y_pred_clean = [str(label).strip().strip('"').strip("'") for label in y_pred]
        
        # 确保长度一致
        min_len = min(len(y_true_clean), len(y_pred_clean))
        y_true_clean = y_true_clean[:min_len]
        y_pred_clean = y_pred_clean[:min_len]
        
        if len(y_true_clean) == 0:
            return 0.0, 0.0, 0.0, 0.0
        
        # 计算指标
        acc = accuracy_score(y_true_clean, y_pred_clean)
        precision = precision_score(y_true_clean, y_pred_clean, average='weighted', zero_division=0)
        recall = recall_score(y_true_clean, y_pred_clean, average='weighted', zero_division=0)
        f1 = f1_score(y_true_clean, y_pred_clean, average='weighted', zero_division=0)
        
        return acc, precision, recall, f1
    except Exception as e:
        print(f"Error calculating multiclass metrics: {e}")
        return 0.0, 0.0, 0.0, 0.0

def process_binary_query(query_name, base_dir):
    """处理二分类查询 (q1, q3, q5) - 使用all文件作为ground truth"""
    print(f"\n处理二分类查询: {query_name}")
    
    # 加载all数据作为ground truth
    all_file = base_dir / "labels" / "all" / f"{query_name}_all.csv"
    all_ids = load_csv_ids(all_file)
    
    if not all_ids:
        print(f"Warning: 无法加载 {query_name} 的all数据")
        return None
    
    print(f"All IDs数量 (作为Ground Truth): {len(all_ids)}")
    
    # 计算sema三次运行的平均指标
    sema_metrics = []
    
    for run in [1, 2, 3]:
        print(f"  处理Sema第{run}次运行...")
        
        sema_file = base_dir / "results" / "sema" / str(run) / f"{query_name}_result.csv"
        sema_pred_ids = load_csv_ids(sema_file)
        
        if sema_pred_ids:
            sema_acc, sema_prec, sema_rec, sema_f1 = calculate_binary_metrics(
                all_ids, sema_pred_ids, all_ids
            )
            sema_metrics.append((sema_acc, sema_prec, sema_rec, sema_f1))
            print(f"    Sema Run {run}: ACC={sema_acc:.4f}, PRE={sema_prec:.4f}, REC={sema_rec:.4f}, F1={sema_f1:.4f}")
    
    # 计算sema平均指标
    if sema_metrics:
        sema_avg = np.mean(sema_metrics, axis=0)
        print(f"  Sema平均: ACC={sema_avg[0]:.4f}, PRE={sema_avg[1]:.4f}, REC={sema_avg[2]:.4f}, F1={sema_avg[3]:.4f}")
    else:
        sema_avg = None
    
    # 计算lotus单次运行
    print(f"  处理Lotus...")
    lotus_file = base_dir / "results" / "lotus" / f"{query_name}_result.csv"
    lotus_pred_ids = load_csv_ids(lotus_file)
    
    if lotus_pred_ids:
        lotus_acc, lotus_prec, lotus_rec, lotus_f1 = calculate_binary_metrics(
            all_ids, lotus_pred_ids, all_ids
        )
        lotus_avg = (lotus_acc, lotus_prec, lotus_rec, lotus_f1)
        print(f"    Lotus: ACC={lotus_acc:.4f}, PRE={lotus_prec:.4f}, REC={lotus_rec:.4f}, F1={lotus_f1:.4f}")
    else:
        lotus_avg = None

    # 计算flock单次运行
    print(f"  处理Flock...")
    flock_file = base_dir / "results" / "flock" / f"{query_name}_result.csv"
    flock_pred_ids = load_csv_ids(flock_file)

    if flock_pred_ids:
        flock_acc, flock_prec, flock_rec, flock_f1 = calculate_binary_metrics(
            all_ids, flock_pred_ids, all_ids
        )
        flock_avg = (flock_acc, flock_prec, flock_rec, flock_f1)
        print(f"    Flock: ACC={flock_acc:.4f}, PRE={flock_prec:.4f}, REC={flock_rec:.4f}, F1={flock_f1:.4f}")
    else:
        flock_avg = None

    # 计算pz单次运行
    print(f"  处理Pz...")
    pz_file = base_dir / "results" / "pz" / f"{query_name}_result.csv"
    pz_pred_ids = load_csv_ids(pz_file)

    if pz_pred_ids:
        pz_acc, pz_prec, pz_rec, pz_f1 = calculate_binary_metrics(
            all_ids, pz_pred_ids, all_ids
        )
        pz_avg = (pz_acc, pz_prec, pz_rec, pz_f1)
        print(f"    Pz: ACC={pz_acc:.4f}, PRE={pz_prec:.4f}, REC={pz_rec:.4f}, F1={pz_f1:.4f}")
    else:
        pz_avg = None
    
    return {
        'query': query_name,
        'task_type': 'binary',
        'lotus': lotus_avg,
        'sema': sema_avg,
        'flock': flock_avg,
        'pz': pz_avg
    }

def process_multiclass_query(query_name, base_dir):
    """处理多分类查询 (q2, q4)"""
    print(f"\n处理多分类查询: {query_name}")
    
    # 加载label数据
    label_file = base_dir / "labels" / "label" / f"{query_name}_label.csv"
    ground_truth_labels = load_csv_labels(label_file)
    
    if not ground_truth_labels:
        print(f"Warning: 无法加载 {query_name} 的标签数据")
        return None
    
    print(f"Ground Truth数量: {len(ground_truth_labels)}")
    
    # 计算sema三次运行的平均指标
    sema_metrics = []
    
    for run in [1, 2, 3]:
        print(f"  处理Sema第{run}次运行...")
        
        sema_file = base_dir / "results" / "sema" / str(run) / f"{query_name}_result.csv"
        sema_pred_labels = load_csv_labels(sema_file)
        
        if sema_pred_labels:
            # 确保长度一致
            min_len = min(len(ground_truth_labels), len(sema_pred_labels))
            y_true = ground_truth_labels[:min_len]
            y_pred = sema_pred_labels[:min_len]
            
            sema_acc, sema_prec, sema_rec, sema_f1 = calculate_multiclass_metrics(y_true, y_pred)
            sema_metrics.append((sema_acc, sema_prec, sema_rec, sema_f1))
            print(f"    Sema Run {run}: ACC={sema_acc:.4f}, PRE={sema_prec:.4f}, REC={sema_rec:.4f}, F1={sema_f1:.4f}")
    
    # 计算sema平均指标
    if sema_metrics:
        sema_avg = np.mean(sema_metrics, axis=0)
        print(f"  Sema平均: ACC={sema_avg[0]:.4f}, PRE={sema_avg[1]:.4f}, REC={sema_avg[2]:.4f}, F1={sema_avg[3]:.4f}")
    else:
        sema_avg = None
    
    # 计算lotus单次运行
    print(f"  处理Lotus...")
    lotus_file = base_dir / "results" / "lotus" / f"{query_name}_result.csv"
    lotus_pred_labels = load_csv_labels(lotus_file)
    
    if lotus_pred_labels:
        # 确保长度一致
        min_len = min(len(ground_truth_labels), len(lotus_pred_labels))
        y_true = ground_truth_labels[:min_len]
        y_pred = lotus_pred_labels[:min_len]
        
        lotus_acc, lotus_prec, lotus_rec, lotus_f1 = calculate_multiclass_metrics(y_true, y_pred)
        lotus_avg = (lotus_acc, lotus_prec, lotus_rec, lotus_f1)
        print(f"    Lotus: ACC={lotus_acc:.4f}, PRE={lotus_prec:.4f}, REC={lotus_rec:.4f}, F1={lotus_f1:.4f}")
    else:
        lotus_avg = None

    # 计算flock单次运行
    print(f"  处理Flock...")
    flock_file = base_dir / "results" / "flock" / f"{query_name}_result.csv"
    flock_pred_labels = load_csv_labels(flock_file)

    if flock_pred_labels:
        # 确保长度一致
        min_len = min(len(ground_truth_labels), len(flock_pred_labels))
        y_true = ground_truth_labels[:min_len]
        y_pred = flock_pred_labels[:min_len]

        flock_acc, flock_prec, flock_rec, flock_f1 = calculate_multiclass_metrics(y_true, y_pred)
        flock_avg = (flock_acc, flock_prec, flock_rec, flock_f1)
        print(f"    Flock: ACC={flock_acc:.4f}, PRE={flock_prec:.4f}, REC={flock_rec:.4f}, F1={flock_f1:.4f}")
    else:
        flock_avg = None

    # 计算pz单次运行
    print(f"  处理Pz...")
    pz_file = base_dir / "results" / "pz" / f"{query_name}_result.csv"
    pz_pred_labels = load_csv_labels(pz_file)

    if pz_pred_labels:
        # 确保长度一致
        min_len = min(len(ground_truth_labels), len(pz_pred_labels))
        y_true = ground_truth_labels[:min_len]
        y_pred = pz_pred_labels[:min_len]

        pz_acc, pz_prec, pz_rec, pz_f1 = calculate_multiclass_metrics(y_true, y_pred)
        pz_avg = (pz_acc, pz_prec, pz_rec, pz_f1)
        print(f"    Pz: ACC={pz_acc:.4f}, PRE={pz_prec:.4f}, REC={pz_rec:.4f}, F1={pz_f1:.4f}")
    else:
        pz_avg = None
    
    return {
        'query': query_name,
        'task_type': 'multiclass',
        'lotus': lotus_avg,
        'sema': sema_avg,
        'flock': flock_avg,
        'pz': pz_avg
    }

def main():
    """主函数"""
    base_dir = Path(__file__).parent.parent
    print(f"基础目录: {base_dir}")
    
    # 查询列表
    binary_queries = ['q1', 'q3', 'q5']  # 二分类任务
    multiclass_queries = ['q2', 'q4']    # 多分类任务
    
    # 存储所有结果
    all_results = []
    
    # 处理二分类查询
    for query in binary_queries:
        result = process_binary_query(query, base_dir)
        if result:
            all_results.append(result)
    
    # 处理多分类查询
    for query in multiclass_queries:
        result = process_multiclass_query(query, base_dir)
        if result:
            all_results.append(result)
    
    # 生成最终报告
    print("\n" + "="*80)
    print("最终报告")
    print("="*80)
    
    # Lotus报告
    print("\nLotus结果:")
    print("-" * 50)
    lotus_results = [r for r in all_results if r['lotus'] is not None]
    if lotus_results:
        for result in lotus_results:
            metrics = result['lotus']
            task_type = result['task_type']
            print(f"{result['query']} ({task_type}): ACC={metrics[0]:.4f}, PRE={metrics[1]:.4f}, REC={metrics[2]:.4f}, F1={metrics[3]:.4f}")
    else:
        print("无Lotus结果")

    # Flock报告
    print("\nFlock结果:")
    print("-" * 50)
    flock_results = [r for r in all_results if r['flock'] is not None]
    if flock_results:
        for result in flock_results:
            metrics = result['flock']
            task_type = result['task_type']
            print(f"{result['query']} ({task_type}): ACC={metrics[0]:.4f}, PRE={metrics[1]:.4f}, REC={metrics[2]:.4f}, F1={metrics[3]:.4f}")
    else:
        print("无Flock结果")

    # Pz报告
    print("\nPz结果:")
    print("-" * 50)
    pz_results = [r for r in all_results if r.get('pz') is not None]
    if pz_results:
        for result in pz_results:
            metrics = result['pz']
            task_type = result['task_type']
            print(f"{result['query']} ({task_type}): ACC={metrics[0]:.4f}, PRE={metrics[1]:.4f}, REC={metrics[2]:.4f}, F1={metrics[3]:.4f}")
    else:
        print("无Pz结果")
    
    # Sema报告
    print("\nSema结果:")
    print("-" * 50)
    sema_results = [r for r in all_results if r['sema'] is not None]
    if sema_results:
        for result in sema_results:
            metrics = result['sema']
            task_type = result['task_type']
            print(f"{result['query']} ({task_type}): ACC={metrics[0]:.4f}, PRE={metrics[1]:.4f}, REC={metrics[2]:.4f}, F1={metrics[3]:.4f}")
    else:
        print("无Sema结果")
    
    # 保存结果到CSV
    output_file = base_dir / "results" / "metrics_summary.csv"
    
    summary_data = []
    for result in all_results:
        row = {
            'query': result['query'],
            'task_type': result['task_type']
        }
        
        if result['lotus'] is not None:
            row.update({
                'lotus_acc': result['lotus'][0],
                'lotus_precision': result['lotus'][1],
                'lotus_recall': result['lotus'][2],
                'lotus_f1': result['lotus'][3]
            })
        else:
            row.update({
                'lotus_acc': np.nan,
                'lotus_precision': np.nan,
                'lotus_recall': np.nan,
                'lotus_f1': np.nan
            })
        
        if result.get('flock') is not None:
            row.update({
                'flock_acc': result['flock'][0],
                'flock_precision': result['flock'][1],
                'flock_recall': result['flock'][2],
                'flock_f1': result['flock'][3]
            })
        else:
            row.update({
                'flock_acc': np.nan,
                'flock_precision': np.nan,
                'flock_recall': np.nan,
                'flock_f1': np.nan
            })

        if result.get('pz') is not None:
            row.update({
                'pz_acc': result['pz'][0],
                'pz_precision': result['pz'][1],
                'pz_recall': result['pz'][2],
                'pz_f1': result['pz'][3]
            })
        else:
            row.update({
                'pz_acc': np.nan,
                'pz_precision': np.nan,
                'pz_recall': np.nan,
                'pz_f1': np.nan
            })

        if result['sema'] is not None:
            row.update({
                'sema_acc': result['sema'][0],
                'sema_precision': result['sema'][1],
                'sema_recall': result['sema'][2],
                'sema_f1': result['sema'][3]
            })
        else:
            row.update({
                'sema_acc': np.nan,
                'sema_precision': np.nan,
                'sema_recall': np.nan,
                'sema_f1': np.nan
            })
        
        summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(output_file, index=False)
    print(f"\n结果已保存到: {output_file}")

if __name__ == "__main__":
    main()
