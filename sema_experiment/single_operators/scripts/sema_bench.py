#!/usr/bin/env python3
"""
Script to run sema queries multiple times and calculate average execution time.
Each query is run 3 times and results are saved to results/1, results/2, results/3 directories.
"""

import os
import subprocess
import time
import statistics
import sys
import csv
from pathlib import Path

# Configuration
DUCKDB_BINARY = "/home/qikangkang/DuckDB-S/build/release/duckdb"
QUERIES_DIR = "/home/qikangkang/DuckDB-S/sema_experiment/single_operators/queries/sema"
DATA_DIR = "/home/qikangkang/DuckDB-S/data/bird"
RESULTS_BASE_DIR = "/home/qikangkang/DuckDB-S/sema_experiment/single_operators/results"
CSV_OUTPUT_FILE = "/home/qikangkang/DuckDB-S/sema_experiment/single_operators/results/sema_bench.csv"

# Database mapping
DB_MAPPING = {
    "q1": "social_media.duckdb",
    # "q2": "superstore.duckdb", 
    "q3": "chicago_crime.duckdb",
    # "q4": "food_inspection.duckdb",
    "q5": "food_inspection_2.duckdb"
}

def modify_query_for_stdout(query_file):
    """修改SQL查询文件，将COPY TO文件改为输出到stdout"""
    with open(query_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 将 COPY ... TO 'filename.csv' 改为 COPY ... TO STDOUT
    modified_content = content.replace("TO '", "TO STDOUT WITH (FORMAT CSV, HEADER);\n-- Original: TO '")
    
    return modified_content

def run_query(query_file, db_file, run_number):
    """
    Run a single query and return execution time and output.
    
    Args:
        query_file: Path to the SQL query file
        db_file: Path to the database file
        run_number: Which run this is (1, 2, or 3)
    
    Returns:
        tuple: (execution_time, success, output)
    """
    try:
        # 修改查询内容以输出到stdout
        modified_query = modify_query_for_stdout(query_file)
        
        # 构建DuckDB命令
        cmd = [DUCKDB_BINARY, db_file, "-c", modified_query]
        
        # Start timing
        start_time = time.time()
        
        # Run the query
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
        )
        
        # End timing
        end_time = time.time()
        execution_time = end_time - start_time
        
        if result.returncode == 0:
            return execution_time, True, result.stdout
        else:
            print(f"Error running query {query_file} (run {run_number}):")
            print(f"STDERR: {result.stderr}")
            return execution_time, False, result.stderr
            
    except subprocess.TimeoutExpired:
        print(f"Query {query_file} timed out (run {run_number})")
        return 300.0, False, "Query timed out"
    except Exception as e:
        print(f"Exception running query {query_file} (run {run_number}): {e}")
        return 0.0, False, str(e)

def save_results(query_name, run_number, execution_time, success, output):
    """
    Save query results to the appropriate directory.
    
    Args:
        query_name: Name of the query (q1, q2, etc.)
        run_number: Which run this is (1, 2, or 3)
        execution_time: Time taken to execute
        success: Whether the query succeeded
        output: Query output or error message
    """
    results_dir = os.path.join(RESULTS_BASE_DIR, "sema", str(run_number))
    os.makedirs(results_dir, exist_ok=True)
    
    # Save SQL output as CSV file
    if success:
        output_file = os.path.join(results_dir, f"{query_name}_result.csv")
        
        # 将stdout内容保存为CSV文件
        if output.strip():
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(output)
            print(f"    ✓ 结果已保存到: {output_file}")
        else:
            print(f"    ⚠ 警告: 查询没有返回任何结果")
            # 创建一个空的CSV文件
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write("")
    else:
        # If failed, save error message as text file
        error_file = os.path.join(results_dir, f"{query_name}_error.txt")
        with open(error_file, 'w', encoding='utf-8') as f:
            f.write(f"Query failed after {execution_time:.4f} seconds\n")
            f.write(f"Error: {output}")
        print(f"    ✗ 错误已保存到: {error_file}")

def save_csv_results(all_results):
    """
    Save all query results to CSV file.
    
    Args:
        all_results: List of dictionaries containing query results
    """
    os.makedirs(os.path.dirname(CSV_OUTPUT_FILE), exist_ok=True)
    
    with open(CSV_OUTPUT_FILE, 'w', newline='') as csvfile:
        fieldnames = ['query_name', 'database', 'run_1_time', 'run_2_time', 'run_3_time', 
                     'avg_time', 'successful_runs', 'total_runs']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for result in all_results:
            writer.writerow(result)

def main():
    """Main function to run all queries."""
    print("开始 Sema 查询基准测试...")
    print(f"DuckDB 二进制文件: {DUCKDB_BINARY}")
    print(f"查询目录: {QUERIES_DIR}")
    print(f"数据目录: {DATA_DIR}")
    print(f"结果目录: {RESULTS_BASE_DIR}")
    print(f"CSV 输出文件: {CSV_OUTPUT_FILE}")
    print("-" * 50)
    
    # Check if DuckDB binary exists
    if not os.path.exists(DUCKDB_BINARY):
        print(f"错误: 未找到 DuckDB 二进制文件: {DUCKDB_BINARY}")
        sys.exit(1)
    
    # Store all results for CSV output
    all_results = []
    
    # Process each query
    for query_name, db_name in DB_MAPPING.items():
        print(f"\n处理查询: {query_name}")
        print(f"对应数据库: {db_name}")
        print("-" * 30)
        
        query_file = os.path.join(QUERIES_DIR, f"{query_name}.sql")
        db_file = os.path.join(DATA_DIR, db_name)
        
        # Check if files exist
        if not os.path.exists(query_file):
            print(f"警告: 查询文件不存在 {query_file}，跳过...")
            continue
            
        if not os.path.exists(db_file):
            print(f"警告: 数据库文件不存在 {db_file}，跳过...")
            continue
        
        execution_times = []
        successful_runs = 0
        run_results = {}  # Store individual run results
        
        # Run each query 3 times
        for run_number in range(1, 4):
            print(f"  运行 {run_number}/3...")
            
            execution_time, success, output = run_query(query_file, db_file, run_number)
            
            # Save individual run results
            save_results(query_name, run_number, execution_time, success, output)
            
            # Store results for CSV
            run_results[f'run_{run_number}_time'] = execution_time
            run_results[f'run_{run_number}_success'] = success
            
            if success:
                execution_times.append(execution_time)
                successful_runs += 1
                print(f"    ✓ 查询执行成功，耗时: {execution_time:.4f}秒")
            else:
                print(f"    ✗ 查询执行失败，耗时: {execution_time:.4f}秒")
        
        # Calculate average time
        if execution_times:
            avg_time = statistics.mean(execution_times)
            print(f"  平均执行时间: {avg_time:.4f}秒 (成功运行: {successful_runs}/3)")
        else:
            avg_time = 0.0
            print(f"  ✗ 查询 {query_name} 所有运行都失败了")
        
        # Prepare result for CSV
        csv_result = {
            'query_name': query_name,
            'database': db_name,
            'run_1_time': run_results.get('run_1_time', 0.0),
            'run_2_time': run_results.get('run_2_time', 0.0),
            'run_3_time': run_results.get('run_3_time', 0.0),
            'avg_time': avg_time,
            'successful_runs': successful_runs,
            'total_runs': 3
        }
        all_results.append(csv_result)
    
    # Save all results to CSV
    save_csv_results(all_results)
    
    print("\n" + "=" * 50)
    print("基准测试完成!")
    print(f"结果已保存到: {RESULTS_BASE_DIR}")
    print(f"CSV 摘要已保存到: {CSV_OUTPUT_FILE}")

if __name__ == "__main__":
    main()
