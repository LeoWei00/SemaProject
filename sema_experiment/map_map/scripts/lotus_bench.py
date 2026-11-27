#!/usr/bin/env python3
"""
Lotus Benchmark Script
运行lotus查询q14.py和q15.py各3次，记录执行时间并保存结果到CSV文件
"""

import subprocess
import time
import os
import sys
import pandas as pd
from datetime import datetime
import logging

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('lotus_bench.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def run_query(query_path, run_number, output_dir):
    """
    运行单个查询并记录时间
    
    Args:
        query_path: 查询文件路径
        run_number: 运行次数 (1, 2, 3)
        output_dir: 输出目录
    
    Returns:
        tuple: (执行时间, 是否成功, 错误信息)
    """
    start_time = time.time()
    
    try:
        # 切换到查询文件所在目录
        query_dir = os.path.dirname(query_path)
        query_file = os.path.basename(query_path)
        
        # 运行查询
        logger.info(f"运行 {query_file} - 第 {run_number} 次")
        result = subprocess.run(
            [sys.executable, query_file],
            cwd=query_dir,
            capture_output=True,
            text=True,
        )
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        if result.returncode == 0:
            logger.info(f"{query_file} 第 {run_number} 次运行成功，耗时: {execution_time:.2f} 秒")
            
            # 移动生成的CSV文件到结果目录
            csv_file = query_file.replace('.py', '_result.csv')
            source_csv = os.path.join(query_dir, csv_file)
            target_csv = os.path.join(output_dir, csv_file)
            
            if os.path.exists(source_csv):
                os.rename(source_csv, target_csv)
                logger.info(f"结果已保存到: {target_csv}")
            else:
                logger.warning(f"未找到预期的CSV文件: {source_csv}")
            
            return execution_time, True, None
        else:
            logger.error(f"{query_file} 第 {run_number} 次运行失败")
            logger.error(f"错误输出: {result.stderr}")
            return execution_time, False, result.stderr
            
    except subprocess.TimeoutExpired:
        end_time = time.time()
        execution_time = end_time - start_time
        logger.error(f"{query_file} 第 {run_number} 次运行超时 (>{execution_time:.2f} 秒)")
        return execution_time, False, "Timeout"
    except Exception as e:
        end_time = time.time()
        execution_time = end_time - start_time
        logger.error(f"{query_file} 第 {run_number} 次运行异常: {str(e)}")
        return execution_time, False, str(e)

def create_output_directories():
    """创建输出目录"""
    base_dir = "/home/qikangkang/DuckDB-S/sema_experiment/map_map/results/lotus"
    
    for i in range(1, 4):
        dir_path = os.path.join(base_dir, str(i))
        os.makedirs(dir_path, exist_ok=True)
        logger.info(f"创建输出目录: {dir_path}")
    
    return base_dir

def main():
    """主函数"""
    logger.info("开始Lotus基准测试")
    
    # 查询文件路径
    queries = [
        "/home/qikangkang/DuckDB-S/sema_experiment/map_map/queries/lotus/q14.py",
        "/home/qikangkang/DuckDB-S/sema_experiment/map_map/queries/lotus/q15.py"
    ]
    
    # 创建输出目录
    base_output_dir = create_output_directories()
    
    # 结果记录
    results = []
    
    # 运行每个查询3次
    for query_path in queries:
        query_name = os.path.basename(query_path).replace('.py', '')
        logger.info(f"开始运行查询: {query_name}")
        
        for run_num in range(1, 4):
            output_dir = os.path.join(base_output_dir, str(run_num))
            
            execution_time, success, error = run_query(query_path, run_num, output_dir)
            
            # 记录结果
            results.append({
                'query': query_name,
                'run_number': run_num,
                'execution_time': execution_time,
                'success': success,
                'error': error,
                'timestamp': datetime.now().isoformat()
            })
            
            # 在运行之间稍作等待
            if run_num < 3:
                time.sleep(2)
    
    # 保存结果摘要到CSV
    results_df = pd.DataFrame(results)
    summary_file = os.path.join(base_output_dir, 'benchmark_summary.csv')
    results_df.to_csv(summary_file, index=False)
    logger.info(f"基准测试摘要已保存到: {summary_file}")
    
    # 打印统计信息
    logger.info("\n=== 基准测试完成 ===")
    for query in results_df['query'].unique():
        query_results = results_df[results_df['query'] == query]
        successful_runs = query_results[query_results['success'] == True]
        
        if len(successful_runs) > 0:
            avg_time = successful_runs['execution_time'].mean()
            min_time = successful_runs['execution_time'].min()
            max_time = successful_runs['execution_time'].max()
            
            logger.info(f"{query}:")
            logger.info(f"  成功运行: {len(successful_runs)}/3")
            logger.info(f"  平均时间: {avg_time:.2f} 秒")
            logger.info(f"  最短时间: {min_time:.2f} 秒")
            logger.info(f"  最长时间: {max_time:.2f} 秒")
        else:
            logger.warning(f"{query}: 所有运行都失败了")
    
    logger.info("基准测试完成！")

if __name__ == "__main__":
    main()
