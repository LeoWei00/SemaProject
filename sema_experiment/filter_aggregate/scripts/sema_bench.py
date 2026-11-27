#!/usr/bin/env python3
"""
SEMA SQL查询基准测试脚本
运行queries/sema/目录下的SQL查询三次，计算平均时间，并将结果保存到results/sema/1,2,3目录
使用build/release/duckdb二进制文件和data/bird/authors.duckdb数据库
"""

import os
import subprocess
import time
import shutil
import sys
from pathlib import Path

def run_sql_query(sql_file, output_file, run_number, duckdb_path, db_path):
    """
    运行SQL查询并记录执行时间
    
    Args:
        sql_file: SQL文件路径
        output_file: 输出CSV文件路径
        run_number: 运行次数编号
        duckdb_path: DuckDB二进制文件路径
        db_path: 数据库文件路径
    
    Returns:
        tuple: (执行时间, 是否成功)
    """
    print(f"运行 {sql_file} (第{run_number}次)...")
    
    # 读取SQL文件内容
    with open(sql_file, 'r', encoding='utf-8') as f:
        sql_content = f.read()
    
    # 修改输出路径为临时文件
    temp_output = f"temp_output_{run_number}.csv"
    modified_sql = sql_content.replace("'q19_result.csv'", f"'{temp_output}'").replace("'q20_result.csv'", f"'{temp_output}'")
    
    # 创建临时SQL文件
    temp_sql_file = f"temp_query_{run_number}.sql"
    with open(temp_sql_file, 'w', encoding='utf-8') as f:
        f.write(modified_sql)
    
    try:
        # 记录开始时间
        start_time = time.time()
        
        # 运行DuckDB命令，指定数据库文件
        cmd = [duckdb_path, db_path, "-c", f".read {temp_sql_file}"]
        result = subprocess.run(cmd, capture_output=True, text=True)  # 5分钟超时
        
        # 记录结束时间
        end_time = time.time()
        execution_time = end_time - start_time
        
        if result.returncode == 0:
            # 如果成功，移动输出文件到目标位置
            if os.path.exists(temp_output):
                shutil.move(temp_output, output_file)
                print(f"  成功! 执行时间: {execution_time:.2f}秒")
                return execution_time, True
            else:
                print(f"  警告: 没有生成输出文件")
                return execution_time, False
        else:
            print(f"  错误: {result.stderr}")
            return execution_time, False
            
    except subprocess.TimeoutExpired:
        print(f"  超时: 查询执行超过5分钟")
        return 300, False
    except Exception as e:
        print(f"  异常: {str(e)}")
        return 0, False
    finally:
        # 清理临时文件
        for temp_file in [temp_sql_file, temp_output]:
            if os.path.exists(temp_file):
                os.remove(temp_file)

def main():
    # 设置路径
    base_dir = Path("/home/qikangkang/DuckDB-S/sema_experiment/filter_aggregate")
    queries_dir = base_dir / "queries" / "sema"
    results_dir = base_dir / "results" / "sema"
    
    # DuckDB和数据库路径
    duckdb_path = "/home/qikangkang/DuckDB-S/build/release/duckdb"
    db_path = "/home/qikangkang/DuckDB-S/data/bird/authors.duckdb"
    
    # 检查DuckDB二进制文件是否存在
    if not os.path.exists(duckdb_path):
        print(f"错误: DuckDB二进制文件不存在: {duckdb_path}")
        sys.exit(1)
    
    # 检查数据库文件是否存在
    if not os.path.exists(db_path):
        print(f"错误: 数据库文件不存在: {db_path}")
        sys.exit(1)
    
    # 确保结果目录存在
    for i in range(1, 4):
        (results_dir / str(i)).mkdir(parents=True, exist_ok=True)
    
    # SQL文件列表
    sql_files = ["q19.sql", "q20.sql"]
    
    # 存储所有执行时间
    all_times = {}
    
    print("开始SEMA SQL查询基准测试...")
    print(f"使用DuckDB: {duckdb_path}")
    print(f"使用数据库: {db_path}")
    print("=" * 50)
    
    for sql_file in sql_files:
        print(f"\n处理 {sql_file}:")
        print("-" * 30)
        
        times = []
        successful_runs = 0
        
        for run_num in range(1, 4):
            # 设置输出文件路径
            output_file = results_dir / str(run_num) / f"{sql_file.replace('.sql', '_result.csv')}"
            
            # 运行查询
            exec_time, success = run_sql_query(
                queries_dir / sql_file,
                output_file,
                run_num,
                duckdb_path,
                db_path
            )
            
            times.append(exec_time)
            if success:
                successful_runs += 1
        
        # 计算统计信息
        if times:
            avg_time = sum(times) / len(times)
            min_time = min(times)
            max_time = max(times)
            
            all_times[sql_file] = {
                'times': times,
                'avg': avg_time,
                'min': min_time,
                'max': max_time,
                'successful_runs': successful_runs
            }
            
            print(f"\n{sql_file} 统计:")
            print(f"  成功运行: {successful_runs}/3")
            print(f"  平均时间: {avg_time:.2f}秒")
            print(f"  最短时间: {min_time:.2f}秒")
            print(f"  最长时间: {max_time:.2f}秒")
        else:
            print(f"\n{sql_file}: 没有成功运行")
    
    # 输出总体统计
    print("\n" + "=" * 50)
    print("总体统计:")
    print("=" * 50)
    
    total_avg = 0
    total_queries = 0
    
    for sql_file, stats in all_times.items():
        if stats['successful_runs'] > 0:
            print(f"{sql_file}:")
            print(f"  平均时间: {stats['avg']:.2f}秒")
            print(f"  成功率: {stats['successful_runs']}/3 ({stats['successful_runs']/3*100:.1f}%)")
            total_avg += stats['avg']
            total_queries += 1
    
    if total_queries > 0:
        overall_avg = total_avg / total_queries
        print(f"\n所有查询平均时间: {overall_avg:.2f}秒")
    
    print(f"\n结果已保存到: {results_dir}")
    print("基准测试完成!")

if __name__ == "__main__":
    main()
