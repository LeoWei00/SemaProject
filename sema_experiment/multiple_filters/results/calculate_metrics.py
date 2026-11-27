#!/usr/bin/env python3
"""
计算lotus、sema 和 flockmtl 查询结果的 acc, precision, f1-score, recall 指标。
以 all 目录下的 csv 文件为全集，以 27B 目录下的文件作为 ground truth。
lotus 和 sema 计算三次运行的平均值；flockmtl 只计算一次。
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def load_csv_ids(file_path, id_column=None):
    """加载CSV文件中的ID列"""
    try:
        df = pd.read_csv(file_path)
        if id_column is None:
            # 自动检测ID列名
            possible_id_columns = ['id', 'coin_id', 'user_review_rowid', 'user_review_id', 'twitter_id', 'movie_id']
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

def calculate_metrics(y_true, y_pred, all_ids):
    """计算分类指标"""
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
        print(f"Error calculating metrics: {e}")
        return 0.0, 0.0, 0.0, 0.0

def calculate_query_metrics(query_name, base_dir):
    """计算单个查询的指标"""
    print(f"\n处理查询: {query_name}")
    
    # 加载all和27B标签
    all_file = base_dir / "labels" / "all" / f"{query_name}_all.csv"
    label_file = base_dir / "labels" / "label" /f"{query_name}_label.csv"
    
    all_ids = load_csv_ids(all_file)
    ground_truth_ids = load_csv_ids(label_file)
    
    if not all_ids or not ground_truth_ids:
        print(f"Warning: 无法加载 {query_name} 的标签数据")
        return None
    
    print(f"All IDs数量: {len(all_ids)}")
    print(f"27B Ground Truth数量: {len(ground_truth_ids)}")
    
    # 计算三次运行的平均指标
    lotus_metrics = []
    sema_metrics = []
    flockmtl_metrics = None
    
    for run in [1, 2, 3]:
        print(f"  处理第{run}次运行...")
        
        # Lotus结果
        lotus_file = base_dir / "results" / "lotus" / str(run) / f"{query_name}_result.csv"
        lotus_pred_ids = load_csv_ids(lotus_file)
        if lotus_pred_ids:
            lotus_acc, lotus_prec, lotus_rec, lotus_f1 = calculate_metrics(
                ground_truth_ids, lotus_pred_ids, all_ids
            )
            lotus_metrics.append((lotus_acc, lotus_prec, lotus_rec, lotus_f1))
            print(f"    Lotus Run {run}: ACC={lotus_acc:.4f}, PRE={lotus_prec:.4f}, REC={lotus_rec:.4f}, F1={lotus_f1:.4f}")
        
        # Sema结果
        sema_file = base_dir / "results" / "sema" / str(run) / f"{query_name}_result.csv"
        sema_pred_ids = load_csv_ids(sema_file)
        if sema_pred_ids:
            sema_acc, sema_prec, sema_rec, sema_f1 = calculate_metrics(
                ground_truth_ids, sema_pred_ids, all_ids
            )
            sema_metrics.append((sema_acc, sema_prec, sema_rec, sema_f1))
            print(f"    Sema Run {run}: ACC={sema_acc:.4f}, PRE={sema_prec:.4f}, REC={sema_rec:.4f}, F1={sema_f1:.4f}")

    # FlockMTL结果（只计算一次）
    flock_dirs = ["flockmtl", "flock"]  # 兼容可能的目录命名
    flock_file_path = None
    for d in flock_dirs:
        candidate = base_dir / "results" / d / f"{query_name}_result.csv"
        if candidate.exists():
            flock_file_path = candidate
            break
    if flock_file_path is not None:
        flock_pred_ids = load_csv_ids(flock_file_path)
        if flock_pred_ids:
            f_acc, f_prec, f_rec, f_f1 = calculate_metrics(
                ground_truth_ids, flock_pred_ids, all_ids
            )
            flockmtl_metrics = (f_acc, f_prec, f_rec, f_f1)
            print(f"  FlockMTL: ACC={f_acc:.4f}, PRE={f_prec:.4f}, REC={f_rec:.4f}, F1={f_f1:.4f}")
    
    # 计算平均指标
    if lotus_metrics:
        lotus_avg = np.mean(lotus_metrics, axis=0)
        print(f"  Lotus平均: ACC={lotus_avg[0]:.4f}, PRE={lotus_avg[1]:.4f}, REC={lotus_avg[2]:.4f}, F1={lotus_avg[3]:.4f}")
    else:
        lotus_avg = None
    
    if sema_metrics:
        sema_avg = np.mean(sema_metrics, axis=0)
        print(f"  Sema平均: ACC={sema_avg[0]:.4f}, PRE={sema_avg[1]:.4f}, REC={sema_avg[2]:.4f}, F1={sema_avg[3]:.4f}")
    else:
        sema_avg = None
    
    return {
        'query': query_name,
        'lotus': lotus_avg,
        'sema': sema_avg,
        'flockmtl': flockmtl_metrics
    }

def main():
    """主函数"""
    base_dir = Path(__file__).parent.parent
    print(f"基础目录: {base_dir}")
    
    # 查询列表
    queries = ['q6', 'q7', 'q8', 'q9', 'q10']
    
    # 存储所有结果
    all_results = []
    
    for query in queries:
        result = calculate_query_metrics(query, base_dir)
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
            print(f"{result['query']}: ACC={metrics[0]:.4f}, PRE={metrics[1]:.4f}, REC={metrics[2]:.4f}, F1={metrics[3]:.4f}")
    else:
        print("无Lotus结果")
    
    # Sema报告
    print("\nSema结果:")
    print("-" * 50)
    sema_results = [r for r in all_results if r['sema'] is not None]
    if sema_results:
        
        for result in sema_results:
            metrics = result['sema']
            print(f"{result['query']}: ACC={metrics[0]:.4f}, PRE={metrics[1]:.4f}, REC={metrics[2]:.4f}, F1={metrics[3]:.4f}")
    else:
        print("无Sema结果")

    # FlockMTL报告
    print("\nFlockMTL结果:")
    print("-" * 50)
    flock_results = [r for r in all_results if r.get('flockmtl') is not None]
    if flock_results:
        for result in flock_results:
            metrics = result['flockmtl']
            print(f"{result['query']}: ACC={metrics[0]:.4f}, PRE={metrics[1]:.4f}, REC={metrics[2]:.4f}, F1={metrics[3]:.4f}")
    else:
        print("无FlockMTL结果")
    
    # 保存结果到CSV
    output_file = base_dir / "results" / "metrics_summary.csv"
    
    summary_data = []
    for result in all_results:
        row = {'query': result['query']}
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

        if result.get('flockmtl') is not None:
            row.update({
                'flockmtl_acc': result['flockmtl'][0],
                'flockmtl_precision': result['flockmtl'][1],
                'flockmtl_recall': result['flockmtl'][2],
                'flockmtl_f1': result['flockmtl'][3]
            })
        else:
            row.update({
                'flockmtl_acc': np.nan,
                'flockmtl_precision': np.nan,
                'flockmtl_recall': np.nan,
                'flockmtl_f1': np.nan
            })
        
        summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(output_file, index=False)
    print(f"\n结果已保存到: {output_file}")

if __name__ == "__main__":
    main()
