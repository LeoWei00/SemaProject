#!/usr/bin/env python3
"""
SEMA Benchmark Script
运行queries/sema下的SQL命令三次，记录平均时间，并将结果保存到results/sema/1, 2, 3目录下
"""

import os
import subprocess
import time
import statistics
import csv
from pathlib import Path
import sys

def create_directories():
    """创建结果目录"""
    base_dir = Path(__file__).parent.parent
    results_dir = base_dir / "results" / "sema"
    
    for i in range(1, 4):
        dir_path = results_dir / str(i)
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"创建目录: {dir_path}")
    
    return results_dir

def run_sql_query(sql_file_path, output_dir, run_number, db_path):
    """运行单个SQL查询并返回执行时间"""
    print(f"运行 {sql_file_path} (第{run_number}次)")
    
    # 修改SQL文件中的输出路径
    with open(sql_file_path, 'r', encoding='utf-8') as f:
        sql_content = f.read()
    
    # 提取文件名（不含扩展名）
    query_name = Path(sql_file_path).stem
    output_file = output_dir / f"{query_name}_result.csv"
    
    # 替换SQL中的输出路径
    modified_sql = sql_content.replace(f"'{query_name}_result.csv'", f"'{output_file}'")
    
    # 创建临时SQL文件
    temp_sql_path = output_dir / f"temp_{query_name}.sql"
    with open(temp_sql_path, 'w', encoding='utf-8') as f:
        f.write(modified_sql)
    
    try:
        # 运行DuckDB命令，加载数据库文件
        start_time = time.time()
        result = subprocess.run(
            [str(Path(__file__).parent.parent.parent.parent / 'build' / 'release' / 'duckdb'), db_path, '-c', f".read '{temp_sql_path}'"],
            capture_output=True,
            text=True,
        )
        end_time = time.time()
        
        execution_time = end_time - start_time
        
        if result.returncode == 0:
            print(f"  ✓ 成功完成，耗时: {execution_time:.2f}秒")
            return execution_time, True
        else:
            print(f"  ✗ 执行失败: {result.stderr}")
            return execution_time, False
            
    except subprocess.TimeoutExpired:
        print(f"  ✗ 执行超时")
        return 300.0, False
    except Exception as e:
        print(f"  ✗ 执行出错: {e}")
        return 0.0, False
    finally:
        # 清理临时文件
        if temp_sql_path.exists():
            temp_sql_path.unlink()

def run_benchmark():
    """运行基准测试"""
    base_dir = Path(__file__).parent.parent
    queries_dir = base_dir / "queries" / "sema"
    results_dir = create_directories()
    
    # 数据库文件路径 - data/bird在DuckDB-S根目录下
    db_path = base_dir.parent.parent / "data" / "bird" / "social_media.duckdb"
    
    if not db_path.exists():
        print(f"错误: 数据库文件不存在: {db_path}")
        return
    
    print(f"使用数据库: {db_path}")
    
    # 获取所有SQL文件
    sql_files = list(queries_dir.glob("*.sql"))
    if not sql_files:
        print("未找到SQL文件")
        return
    
    print(f"找到 {len(sql_files)} 个SQL文件")
    
    # 存储所有结果
    all_results = {}
    
    for sql_file in sql_files:
        query_name = sql_file.stem
        print(f"\n=== 处理查询: {query_name} ===")
        
        execution_times = []
        success_count = 0
        
        # 运行3次
        for run_num in range(1, 4):
            output_dir = results_dir / str(run_num)
            exec_time, success = run_sql_query(sql_file, output_dir, run_num, db_path)
            
            execution_times.append(exec_time)
            if success:
                success_count += 1
        
        # 计算统计信息
        if execution_times:
            avg_time = statistics.mean(execution_times)
            min_time = min(execution_times)
            max_time = max(execution_times)
            std_dev = statistics.stdev(execution_times) if len(execution_times) > 1 else 0
            
            all_results[query_name] = {
                'times': execution_times,
                'avg_time': avg_time,
                'min_time': min_time,
                'max_time': max_time,
                'std_dev': std_dev,
                'success_count': success_count,
                'total_runs': len(execution_times)
            }
            
            print(f"  平均时间: {avg_time:.2f}秒")
            print(f"  最短时间: {min_time:.2f}秒")
            print(f"  最长时间: {max_time:.2f}秒")
            print(f"  标准差: {std_dev:.2f}秒")
            print(f"  成功次数: {success_count}/{len(execution_times)}")
    
    # 生成汇总报告
    generate_summary_report(all_results, results_dir)

def generate_summary_report(results, results_dir):
    """生成汇总报告"""
    summary_file = results_dir / "benchmark_summary.csv"
    
    with open(summary_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Query', 'Run1_Time', 'Run2_Time', 'Run3_Time', 
            'Avg_Time', 'Min_Time', 'Max_Time', 'Std_Dev', 
            'Success_Count', 'Total_Runs'
        ])
        
        for query_name, data in results.items():
            writer.writerow([
                query_name,
                f"{data['times'][0]:.2f}",
                f"{data['times'][1]:.2f}",
                f"{data['times'][2]:.2f}",
                f"{data['avg_time']:.2f}",
                f"{data['min_time']:.2f}",
                f"{data['max_time']:.2f}",
                f"{data['std_dev']:.2f}",
                data['success_count'],
                data['total_runs']
            ])
    
    print(f"\n=== 基准测试完成 ===")
    print(f"汇总报告已保存到: {summary_file}")
    
    # 打印汇总信息
    print("\n查询性能汇总:")
    print("-" * 80)
    print(f"{'查询名称':<15} {'平均时间(s)':<12} {'最短时间(s)':<12} {'最长时间(s)':<12} {'成功率':<8}")
    print("-" * 80)
    
    for query_name, data in results.items():
        success_rate = f"{data['success_count']}/{data['total_runs']}"
        print(f"{query_name:<15} {data['avg_time']:<12.2f} {data['min_time']:<12.2f} {data['max_time']:<12.2f} {success_rate:<8}")

if __name__ == "__main__":
    print("SEMA基准测试脚本启动")
    print("=" * 50)
    
    # 检查DuckDB二进制文件是否存在
    duckdb_path = Path(__file__).parent.parent.parent.parent / 'build' / 'release' / 'duckdb'
    if not duckdb_path.exists():
        print(f"✗ 错误: 未找到DuckDB二进制文件: {duckdb_path}")
        print("请确保DuckDB已编译并在build/release目录下")
        sys.exit(1)
    
    try:
        subprocess.run([str(duckdb_path), '--version'], capture_output=True, check=True)
        print(f"✓ DuckDB二进制文件可用: {duckdb_path}")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print(f"✗ 错误: DuckDB二进制文件无法执行: {duckdb_path}")
        sys.exit(1)
    
    run_benchmark()
