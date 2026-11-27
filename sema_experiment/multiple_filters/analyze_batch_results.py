#!/usr/bin/env python3
"""
Batch Results Analysis Script
分析batch实验结果，计算成本指标和准确率指标
"""

import os
import json
import csv
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
import statistics

class BatchResultsAnalyzer:
    def __init__(self, base_dir):
        self.base_dir = Path(base_dir)
        self.batch_dir = self.base_dir / "results" / "batch"
        self.labels_dir = self.base_dir / "labels"
        
        # 配置组合
        self.configs = [
            (1, 1),   # batch_size=1, voting_rounds=1
            (8, 1),   # batch_size=8, voting_rounds=1
            (8, 3),   # batch_size=8, voting_rounds=3
            (16, 1),  # batch_size=16, voting_rounds=1
            (16, 3),  # batch_size=16, voting_rounds=3
        ]
        
        # 查询列表
        self.queries = ["q6", "q7", "q8", "q10"]
        
        # 成本计算参数
        self.input_token_cost = 0.04  # $0.04 per 1M tokens
        self.output_token_cost = 0.08  # $0.08 per 1M tokens
    
    def load_csv_ids(self, file_path):
        """从CSV文件加载ID列表"""
        if not file_path.exists():
            return set()
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                next(reader)  # Skip header
                ids = set()
                for row in reader:
                    if row and row[0].strip():
                        ids.add(row[0].strip())
                return ids
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return set()
    
    def calculate_metrics(self, y_true, y_pred, all_ids):
        """计算准确率、精确率、召回率和F1分数"""
        if not y_true or not y_pred or not all_ids:
            return 0.0, 0.0, 0.0, 0.0
        
        # 转换为集合
        y_true_set = set(y_true)
        y_pred_set = set(y_pred)
        all_ids_set = set(all_ids)
        
        # 计算TP, FP, FN
        tp = len(y_true_set & y_pred_set)  # True Positives
        fp = len(y_pred_set - y_true_set)  # False Positives
        fn = len(y_true_set - y_pred_set)  # False Negatives
        tn = len(all_ids_set - y_true_set - y_pred_set)  # True Negatives
        
        # 计算指标
        if tp + fp == 0:
            precision = 0.0
        else:
            precision = tp / (tp + fp)
        
        if tp + fn == 0:
            recall = 0.0
        else:
            recall = tp / (tp + fn)
        
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * (precision * recall) / (precision + recall)
        
        if tp + fp + fn + tn == 0:
            accuracy = 0.0
        else:
            accuracy = (tp + tn) / (tp + fp + fn + tn)
        
        return accuracy, precision, recall, f1
    
    def extract_token_info_from_profile(self, profile_file):
        """从profile文件中提取token信息"""
        if not profile_file.exists():
            return 0, 0
        
        try:
            with open(profile_file, 'r') as f:
                profile_data = json.load(f)
            
            input_tokens = 0
            output_tokens = 0
            
            # 递归搜索SEM_FILTER操作符来提取token信息
            def search_sem_filter_operators(children):
                nonlocal input_tokens, output_tokens
                for child in children:
                    if child.get('operator_type') == 'SEM_FILTER':
                        extra_info = child.get('extra_info', {})
                        if 'input_tokens' in extra_info:
                            input_tokens += int(extra_info['input_tokens'])
                        if 'output_tokens' in extra_info:
                            output_tokens += int(extra_info['output_tokens'])
                    
                    # 递归搜索子操作符
                    if 'children' in child:
                        search_sem_filter_operators(child['children'])
            
            # 从根节点开始搜索
            if 'children' in profile_data:
                search_sem_filter_operators(profile_data['children'])
            
            return input_tokens, output_tokens
            
        except Exception as e:
            print(f"Error parsing profile file {profile_file}: {e}")
            return 0, 0
    
    def calculate_cost_metrics(self):
        """计算成本指标"""
        print("=== 计算成本指标 ===")
        
        cost_results = []
        
        for batch_size, voting_rounds in self.configs:
            print(f"\n处理配置: batch_size={batch_size}, voting_rounds={voting_rounds}")
            
            for query in self.queries:
                print(f"  处理查询: {query}")
                
                # 收集三次运行的数据
                input_tokens_list = []
                output_tokens_list = []
                execution_times = []
                
                for run_id in [1, 2, 3]:
                    profile_file = self.batch_dir / str(run_id) / f"profile_{query}_batch{batch_size}_voting{voting_rounds}_run{run_id}.json"
                    results_file = self.batch_dir / str(run_id) / f"results_batch{batch_size}_voting{voting_rounds}_run{run_id}.csv"
                    
                    # 提取token信息
                    input_tokens, output_tokens = self.extract_token_info_from_profile(profile_file)
                    input_tokens_list.append(input_tokens)
                    output_tokens_list.append(output_tokens)
                    
                    # 提取执行时间
                    if results_file.exists():
                        try:
                            with open(results_file, 'r') as f:
                                reader = csv.DictReader(f)
                                for row in reader:
                                    if row['query_name'] == query:
                                        execution_times.append(float(row['execution_time']))
                                        break
                        except Exception as e:
                            print(f"    Error reading {results_file}: {e}")
                
                # 计算平均值
                avg_input_tokens = statistics.mean(input_tokens_list) if input_tokens_list else 0
                avg_output_tokens = statistics.mean(output_tokens_list) if output_tokens_list else 0
                avg_execution_time = statistics.mean(execution_times) if execution_times else 0
                
                # 计算成本
                cost = (self.input_token_cost * avg_input_tokens / 1e6 + 
                       self.output_token_cost * avg_output_tokens / 1e6)
                
                cost_results.append({
                    'batch_size': batch_size,
                    'voting_rounds': voting_rounds,
                    'query': query,
                    'avg_input_tokens': avg_input_tokens,
                    'avg_output_tokens': avg_output_tokens,
                    'avg_execution_time': avg_execution_time,
                    'cost': cost
                })
                
                print(f"    平均输入tokens: {avg_input_tokens:.0f}")
                print(f"    平均输出tokens: {avg_output_tokens:.0f}")
                print(f"    平均执行时间: {avg_execution_time:.2f}s")
                print(f"    成本: ${cost:.6f}")
        
        return cost_results
    
    def calculate_accuracy_metrics(self):
        """计算准确率指标"""
        print("\n=== 计算准确率指标 ===")
        
        accuracy_results = []
        
        for batch_size, voting_rounds in self.configs:
            print(f"\n处理配置: batch_size={batch_size}, voting_rounds={voting_rounds}")
            
            for query in self.queries:
                print(f"  处理查询: {query}")
                
                # 加载ground truth
                all_file = self.labels_dir / "all" / f"{query}_all.csv"
                label_file = self.labels_dir / "label" / f"{query}_label.csv"
                
                all_ids = self.load_csv_ids(all_file)
                ground_truth_ids = self.load_csv_ids(label_file)
                
                if not all_ids or not ground_truth_ids:
                    print(f"    Warning: 无法加载 {query} 的标签数据")
                    continue
                
                print(f"    All IDs数量: {len(all_ids)}")
                print(f"    Ground Truth数量: {len(ground_truth_ids)}")
                
                # 收集三次运行的结果
                execution_times = []
                accuracy_scores = []
                precision_scores = []
                f1_scores = []
                
                for run_id in [1, 2, 3]:
                    results_file = self.batch_dir / str(run_id) / f"results_batch{batch_size}_voting{voting_rounds}_run{run_id}.csv"
                    
                    if results_file.exists():
                        try:
                            with open(results_file, 'r') as f:
                                reader = csv.DictReader(f)
                                for row in reader:
                                    if row['query_name'] == query:
                                        execution_times.append(float(row['execution_time']))
                                        
                                        # 解析CSV输出中的ID
                                        csv_output = row['csv_output']
                                        if csv_output and csv_output != '\\n':
                                            # 分割CSV输出并提取ID
                                            lines = csv_output.split('\\n')
                                            if len(lines) > 1:
                                                predicted_ids = [line.strip() for line in lines[1:] if line.strip()]
                                                predicted_ids = [id for id in predicted_ids if id != '']
                                                
                                                # 计算指标
                                                acc, prec, rec, f1 = self.calculate_metrics(
                                                    list(ground_truth_ids), 
                                                    predicted_ids, 
                                                    list(all_ids)
                                                )
                                                accuracy_scores.append(acc)
                                                precision_scores.append(prec)
                                                f1_scores.append(f1)
                                                
                                                print(f"    Run {run_id}: ACC={acc:.4f}, PRE={prec:.4f}, F1={f1:.4f}")
                                        break
                        except Exception as e:
                            print(f"    Error reading {results_file}: {e}")
                
                # 计算平均值
                avg_execution_time = statistics.mean(execution_times) if execution_times else 0
                avg_accuracy = statistics.mean(accuracy_scores) if accuracy_scores else 0
                avg_precision = statistics.mean(precision_scores) if precision_scores else 0
                avg_f1 = statistics.mean(f1_scores) if f1_scores else 0
                
                accuracy_results.append({
                    'batch_size': batch_size,
                    'voting_rounds': voting_rounds,
                    'query': query,
                    'avg_execution_time': avg_execution_time,
                    'avg_accuracy': avg_accuracy,
                    'avg_precision': avg_precision,
                    'avg_f1': avg_f1
                })
                
                print(f"    平均执行时间: {avg_execution_time:.2f}s")
                print(f"    平均准确率: {avg_accuracy:.4f}")
                print(f"    平均精确率: {avg_precision:.4f}")
                print(f"    平均F1分数: {avg_f1:.4f}")
        
        return accuracy_results
    
    def save_results(self, cost_results, accuracy_results):
        """保存结果到CSV文件"""
        # 保存成本结果
        cost_df = pd.DataFrame(cost_results)
        cost_output_file = self.base_dir / "cost_analysis_results.csv"
        cost_df.to_csv(cost_output_file, index=False)
        print(f"\n成本分析结果已保存到: {cost_output_file}")
        
        # 保存准确率结果
        accuracy_df = pd.DataFrame(accuracy_results)
        accuracy_output_file = self.base_dir / "accuracy_analysis_results.csv"
        accuracy_df.to_csv(accuracy_output_file, index=False)
        print(f"准确率分析结果已保存到: {accuracy_output_file}")
        
        # 创建汇总结果
        summary_data = []
        for cost_row in cost_results:
            # 找到对应的准确率结果
            accuracy_row = next(
                (row for row in accuracy_results 
                 if row['batch_size'] == cost_row['batch_size'] 
                 and row['voting_rounds'] == cost_row['voting_rounds'] 
                 and row['query'] == cost_row['query']), 
                None
            )
            
            summary_row = {
                'batch_size': cost_row['batch_size'],
                'voting_rounds': cost_row['voting_rounds'],
                'query': cost_row['query'],
                'avg_execution_time': cost_row['avg_execution_time'],
                'avg_input_tokens': cost_row['avg_input_tokens'],
                'avg_output_tokens': cost_row['avg_output_tokens'],
                'cost': cost_row['cost'],
                'avg_accuracy': accuracy_row['avg_accuracy'] if accuracy_row else 0,
                'avg_precision': accuracy_row['avg_precision'] if accuracy_row else 0,
                'avg_f1': accuracy_row['avg_f1'] if accuracy_row else 0
            }
            summary_data.append(summary_row)
        
        summary_df = pd.DataFrame(summary_data)
        summary_output_file = self.base_dir / "batch_analysis_summary.csv"
        summary_df.to_csv(summary_output_file, index=False)
        print(f"汇总分析结果已保存到: {summary_output_file}")
    
    def run_analysis(self):
        """运行完整分析"""
        print("开始分析batch实验结果...")
        
        # 计算成本指标
        cost_results = self.calculate_cost_metrics()
        
        # 计算准确率指标
        accuracy_results = self.calculate_accuracy_metrics()
        
        # 保存结果
        self.save_results(cost_results, accuracy_results)
        
        print("\n分析完成！")

def main():
    base_dir = "/home/qikangkang/DuckDB-S/sema_experiment/multiple_filters"
    analyzer = BatchResultsAnalyzer(base_dir)
    analyzer.run_analysis()

if __name__ == "__main__":
    main()
