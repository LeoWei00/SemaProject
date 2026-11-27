#!/usr/bin/env python3
"""
Sema Benchmark Script
运行sema查询并记录执行时间
"""

import os
import subprocess
import time
import csv
import sys
from pathlib import Path
import statistics

class SemaBenchmark:
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent
        self.duckdb_binary = "/home/qikangkang/DuckDB-S/build/release/duckdb"
        self.data_dir = "/home/qikangkang/DuckDB-S/data/bird"
        self.queries_dir = self.base_dir / "queries" / "sema"
        self.results_dir = self.base_dir / "results" / "sema"
        
        # 查询与数据库的映射关系
        self.query_db_mapping = {
            "q6": "coinmarketcap.duckdb",
            "q7": "app_store.duckdb", 
            "q8": "app_store.duckdb",
            "q9": "social_media.duckdb",
            "q10": "movies_4.duckdb"
        }
        
        # 创建结果目录
        self.setup_directories()
        
    def setup_directories(self):
        """创建结果目录结构"""
        for i in range(1, 4):
            run_dir = self.results_dir / str(i)
            run_dir.mkdir(parents=True, exist_ok=True)
        print(f"创建结果目录: {self.results_dir}")
        
    def modify_query_for_stdout(self, query_file):
        """修改SQL查询文件，将COPY TO文件改为输出到stdout"""
        query_path = self.queries_dir / query_file
        
        with open(query_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 将 COPY ... TO 'filename.csv' 改为 COPY ... TO STDOUT
        modified_content = content.replace("TO '", "TO STDOUT WITH (FORMAT CSV, HEADER);\n-- Original: TO '")
        
        return modified_content
    
    def execute_query(self, query_file, db_file, run_number):
        """执行单个查询并记录时间"""
        query_path = self.queries_dir / query_file
        db_path = os.path.join(self.data_dir, db_file)
        result_dir = self.results_dir / str(run_number)
        
        if not os.path.exists(query_path):
            print(f"错误: 查询文件不存在 {query_path}")
            return None
            
        if not os.path.exists(db_path):
            print(f"错误: 数据库文件不存在 {db_path}")
            return None
            
        if not os.path.exists(self.duckdb_binary):
            print(f"错误: DuckDB二进制文件不存在 {self.duckdb_binary}")
            return None
        
        # 修改查询内容以输出到stdout
        modified_query = self.modify_query_for_stdout(query_file)
        
        # 构建DuckDB命令
        cmd = [
            self.duckdb_binary,
            db_path,
            "-c",
            modified_query
        ]
        
        print(f"执行查询: {query_file} (运行 {run_number})")
        print(f"数据库: {db_file}")
        print(f"命令: {' '.join(cmd[:3])}...")  # 只显示命令的前3个部分
        
        start_time = time.time()
        
        try:
            # 执行命令
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
            )
            
            end_time = time.time()
            execution_time = end_time - start_time
            
            if result.returncode == 0:
                print(f"查询执行成功，耗时: {execution_time:.3f}秒")
                
                # 保存查询结果到对应目录
                output_file = result_dir / f"{query_file.replace('.sql', '_result.csv')}"
                
                # 将stdout内容保存为CSV文件
                if result.stdout.strip():
                    with open(output_file, 'w', encoding='utf-8') as f:
                        f.write(result.stdout)
                    print(f"结果已保存到: {output_file}")
                else:
                    print(f"警告: 查询没有返回任何结果")
                    # 创建一个空的CSV文件
                    with open(output_file, 'w', encoding='utf-8') as f:
                        f.write("")
                
                return execution_time
            else:
                print(f"查询执行失败，返回码: {result.returncode}")
                print(f"错误输出: {result.stderr}")
                return None
                
        except subprocess.TimeoutExpired:
            print(f"查询执行超时 (5分钟)")
            return None
        except Exception as e:
            print(f"执行查询时发生错误: {e}")
            return None
    
    def run_benchmark(self):
        """运行完整的基准测试"""
        print("开始Sema基准测试...")
        print("=" * 50)
        
        all_results = {}
        
        # 获取所有查询文件
        query_files = ['q8.sql']
        
        print(f"找到查询文件: {query_files}")
        
        for query_file in query_files:
            query_name = query_file.replace('.sql', '')
            db_file = self.query_db_mapping.get(query_name)
            
            if not db_file:
                print(f"警告: 未找到查询 {query_name} 对应的数据库文件")
                continue
                
            print(f"\n处理查询: {query_name}")
            print(f"对应数据库: {db_file}")
            print("-" * 30)
            
            query_results = []
            
            # 每个查询执行3次
            for run_number in range(1, 4):
                execution_time = self.execute_query(query_file, db_file, run_number)
                if execution_time is not None:
                    query_results.append(execution_time)
                else:
                    print(f"运行 {run_number} 失败，跳过")
            
            if query_results:
                all_results[query_name] = query_results
                avg_time = statistics.mean(query_results)
                print(f"查询 {query_name} 平均执行时间: {avg_time:.3f}秒")
            else:
                print(f"查询 {query_name} 所有运行都失败了")
        
        # 保存结果到CSV
        self.save_results_to_csv(all_results)
        
        print("\n基准测试完成!")
        return all_results
    
    def save_results_to_csv(self, results):
        """将结果保存到CSV文件"""
        csv_file = self.results_dir / "benchmark_results.csv"
        
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # 写入表头
            writer.writerow(['Query', 'Run1_Time(s)', 'Run2_Time(s)', 'Run3_Time(s)', 'Average_Time(s)', 'Min_Time(s)', 'Max_Time(s)'])
            
            # 写入数据
            for query_name, times in results.items():
                if len(times) >= 3:
                    # 确保有3次运行结果
                    padded_times = times[:3] + [0] * (3 - len(times)) if len(times) < 3 else times[:3]
                    avg_time = statistics.mean(times)
                    min_time = min(times)
                    max_time = max(times)
                    
                    writer.writerow([
                        query_name,
                        f"{padded_times[0]:.3f}",
                        f"{padded_times[1]:.3f}", 
                        f"{padded_times[2]:.3f}",
                        f"{avg_time:.3f}",
                        f"{min_time:.3f}",
                        f"{max_time:.3f}"
                    ])
                else:
                    # 如果运行次数不足3次，用0填充
                    padded_times = times + [0] * (3 - len(times))
                    avg_time = statistics.mean(times) if times else 0
                    min_time = min(times) if times else 0
                    max_time = max(times) if times else 0
                    
                    writer.writerow([
                        query_name,
                        f"{padded_times[0]:.3f}",
                        f"{padded_times[1]:.3f}",
                        f"{padded_times[2]:.3f}",
                        f"{avg_time:.3f}",
                        f"{min_time:.3f}",
                        f"{max_time:.3f}"
                    ])
        
        print(f"结果已保存到: {csv_file}")

def main():
    """主函数"""
    print("Sema Benchmark Script")
    print("=" * 50)
    
    # 检查必要的文件和目录
    required_paths = [
        "/home/qikangkang/DuckDB-S/build/release/duckdb",
        "/home/qikangkang/DuckDB-S/data/bird"
    ]
    
    for path in required_paths:
        if not os.path.exists(path):
            print(f"错误: 必要路径不存在: {path}")
            sys.exit(1)
    
    # 创建并运行基准测试
    benchmark = SemaBenchmark()
    results = benchmark.run_benchmark()
    
    # 打印总结
    print("\n" + "=" * 50)
    print("测试总结:")
    for query_name, times in results.items():
        if times:
            avg_time = statistics.mean(times)
            print(f"{query_name}: 平均 {avg_time:.3f}秒 (运行次数: {len(times)})")

if __name__ == "__main__":
    main()
