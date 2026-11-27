#!/usr/bin/env python3
"""
Semantic Filter Benchmark Script
测试不同语义过滤器配置下的查询性能
"""

import os
import subprocess
import time
import json
import sys
from pathlib import Path

# 配置参数
DUCKDB_BINARY = "/home/qikangkang/DuckDB-S/build/release/duckdb"
BASE_DIR = "/home/qikangkang/DuckDB-S/sema_experiment/aqe"
QUERIES_DIR = os.path.join(BASE_DIR, "queries")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATA_DIR = "/home/qikangkang/DuckDB-S/data/bird"

# 查询文件配置
QUERY_CONFIGS = {
    "q6": {
        "file": "q6.sql",
        "database": "coinmarketcap.duckdb"
    },
    "q7": {
        "file": "q7.sql", 
        "database": "app_store.duckdb"
    },
    "q8": {
        "file": "q8.sql",
        "database": "app_store.duckdb"
    },
    "q9": {
        "file": "q9.sql",
        "database": "app_store.duckdb"
    },
    "q10": {
        "file": "q10.sql",
        "database": "movies_4.duckdb"
    }
}

# 测试配置
TEST_CONFIGS = [
    # 情况1: 禁用语义过滤器
    {
        "name": "disable_semantic_filter",
        "config": {
            "enable_semantic_filter_multiplexer": "false"
        }
    },
    {
        "name": "accuracy_1",
        "config": {
            "enable_semantic_filter_multiplexer": "true",
            "semantic_filter_accuracy_threshold": "1",
            "semantic_filter_latency_first": "true"
        }
    },
    # 情况2-7: 启用语义过滤器，不同参数组合
    {
        "name": "accuracy_0.95_latency_first",
        "config": {
            "enable_semantic_filter_multiplexer": "true",
            "semantic_filter_accuracy_threshold": "0.95",
            "semantic_filter_latency_first": "true"
        }
    },
    {
        "name": "accuracy_0.95_cost_first",
        "config": {
            "enable_semantic_filter_multiplexer": "true",
            "semantic_filter_accuracy_threshold": "0.95",
            "semantic_filter_latency_first": "false"
        }
    },
    {
        "name": "accuracy_0.90_latency_first",
        "config": {
            "enable_semantic_filter_multiplexer": "true",
            "semantic_filter_accuracy_threshold": "0.90",
            "semantic_filter_latency_first": "true"
        }
    },
    {
        "name": "accuracy_0.90_cost_first",
        "config": {
            "enable_semantic_filter_multiplexer": "true",
            "semantic_filter_accuracy_threshold": "0.90",
            "semantic_filter_latency_first": "false"
        }
    },
    {
        "name": "accuracy_0.80_latency_first",
        "config": {
            "enable_semantic_filter_multiplexer": "true",
            "semantic_filter_accuracy_threshold": "0.80",
            "semantic_filter_latency_first": "true"
        }
    },
    {
        "name": "accuracy_0.80_cost_first",
        "config": {
            "enable_semantic_filter_multiplexer": "true",
            "semantic_filter_accuracy_threshold": "0.80",
            "semantic_filter_latency_first": "false"
        }
    },
    {
        "name": "accuracy_0.70_latency_first",
        "config": {
            "enable_semantic_filter_multiplexer": "true",
            "semantic_filter_accuracy_threshold": "0.70",
            "semantic_filter_latency_first": "true"
        }
    },
    {
        "name": "accuracy_0.70_cost_first",
        "config": {
            "enable_semantic_filter_multiplexer": "true",
            "semantic_filter_accuracy_threshold": "0.70",
            "semantic_filter_latency_first": "false"
        }
    }
]

def create_directories():
    """创建结果目录结构"""
    for config in TEST_CONFIGS:
        config_dir = os.path.join(RESULTS_DIR, config["name"])
        for i in range(1, 4):  # 创建1, 2, 3子目录
            run_dir = os.path.join(config_dir, str(i))
            os.makedirs(run_dir, exist_ok=True)
            print(f"创建目录: {run_dir}")

def run_query_with_config(query_name, config, run_number):
    """运行单个查询并测量时间"""
    query_config = QUERY_CONFIGS[query_name]
    query_file = os.path.join(QUERIES_DIR, query_config["file"])
    database_file = os.path.join(DATA_DIR, query_config["database"])
    
    # 结果目录（需在执行前创建，供profiling输出使用）
    result_dir = os.path.join(RESULTS_DIR, config["name"], str(run_number))
    os.makedirs(result_dir, exist_ok=True)
    profile_output = os.path.join(result_dir, f"{query_name}_profile_run{run_number}.json")
    
    # 构建DuckDB命令
    commands = []
    
    # 附加数据库文件
    commands.append(f".open {database_file}")

     # 设置配置参数
    for key, value in config["config"].items():
        commands.append(f"SET {key} = {value};")
    
    # 启用并配置profiling（JSON输出到结果目录，包含详细的optimizer和planner时间）
    commands.append("PRAGMA enable_profiling = 'json';")
    commands.append("PRAGMA profiling_mode = 'detailed';")
    commands.append(f"PRAGMA profiling_output = '{profile_output}';")
    
    # 读取并执行查询
    commands.append(f".read {query_file}")
    
    # 将命令写入临时文件
    temp_script = f"/tmp/duckdb_script_{query_name}_{config['name']}_{run_number}.sql"
    with open(temp_script, 'w') as f:
        f.write('\n'.join(commands))
    
    try:
        # 运行DuckDB并测量时间
        start_time = time.time()
        result = subprocess.run(
            [DUCKDB_BINARY, "-c", f".read {temp_script}"],
            capture_output=True,
            text=True,
        )
        end_time = time.time()
        
        execution_time = end_time - start_time
        
        # 保存结果
        result_file = os.path.join(result_dir, f"{query_name}_result.csv")
        
        # 如果查询生成了CSV文件，移动到结果目录
        expected_csv = f"{query_name}_result.csv"
        if os.path.exists(expected_csv):
            os.rename(expected_csv, result_file)
        
        # 保存执行日志
        log_file = os.path.join(result_dir, f"{query_name}_log.txt")
        with open(log_file, 'w') as f:
            f.write(f"执行时间: {execution_time:.4f}秒\n")
            f.write(f"返回码: {result.returncode}\n")
            f.write(f"标准输出:\n{result.stdout}\n")
            f.write(f"标准错误:\n{result.stderr}\n")
        
        return execution_time, result.returncode == 0
        
    except subprocess.TimeoutExpired:
        print(f"查询 {query_name} 超时")
        return None, False
    except Exception as e:
        print(f"运行查询 {query_name} 时出错: {e}")
        return None, False
    finally:
        # 清理临时文件
        if os.path.exists(temp_script):
            os.remove(temp_script)

def run_benchmark():
    """运行完整的基准测试"""
    print("开始语义过滤器基准测试...")
    
    # 创建目录结构
    create_directories()
    
    # 存储所有结果
    all_results = {}
    
    for config in TEST_CONFIGS:
        print(f"\n测试配置: {config['name']}")
        config_results = {}
        
        for query_name in QUERY_CONFIGS.keys():
            print(f"  运行查询: {query_name}")
            query_times = []
            successful_runs = 0
            
            # 每个查询运行3次
            for run_num in range(1, 4):
                print(f"    第 {run_num} 次运行...")
                exec_time, success = run_query_with_config(query_name, config, run_num)
                
                if success and exec_time is not None:
                    query_times.append(exec_time)
                    successful_runs += 1
                    print(f"      执行时间: {exec_time:.4f}秒")
                else:
                    print(f"      第 {run_num} 次运行失败")
            
            # 计算平均时间
            if query_times:
                avg_time = sum(query_times) / len(query_times)
                config_results[query_name] = {
                    "average_time": avg_time,
                    "successful_runs": successful_runs,
                    "all_times": query_times
                }
                print(f"    平均执行时间: {avg_time:.4f}秒 (成功 {successful_runs}/3 次)")
            else:
                config_results[query_name] = {
                    "average_time": None,
                    "successful_runs": 0,
                    "all_times": []
                }
                print(f"    查询 {query_name} 全部运行失败")
        
        all_results[config['name']] = config_results
    
    # 保存汇总结果
    summary_file = os.path.join(RESULTS_DIR, "benchmark_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n基准测试完成！结果已保存到: {summary_file}")
    
    # 打印汇总表格
    print("\n=== 基准测试结果汇总 ===")
    print(f"{'配置':<30} {'Q6':<10} {'Q7':<10} {'Q8':<10} {'Q9':<10} {'Q10':<10}")
    print("-" * 80)
    
    for config_name, results in all_results.items():
        row = f"{config_name:<30}"
        for query_name in ['q6', 'q7', 'q8', 'q9', 'q10']:
            if query_name in results and results[query_name]['average_time'] is not None:
                row += f"{results[query_name]['average_time']:.4f}s".ljust(10)
            else:
                row += "FAIL".ljust(10)
        print(row)

if __name__ == "__main__":
    # 检查DuckDB二进制文件是否存在
    if not os.path.exists(DUCKDB_BINARY):
        print(f"错误: DuckDB二进制文件不存在: {DUCKDB_BINARY}")
        sys.exit(1)
    
    # 检查数据目录是否存在
    if not os.path.exists(DATA_DIR):
        print(f"错误: 数据目录不存在: {DATA_DIR}")
        sys.exit(1)
    
    # 运行基准测试
    run_benchmark()
