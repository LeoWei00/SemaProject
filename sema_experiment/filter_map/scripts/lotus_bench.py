#!/usr/bin/env python3
"""
LOTUS Benchmark Script
运行queries/lotus下的Python文件三次，记录平均时间，并将结果保存到results/lotus/1, 2, 3目录下
"""

import os
import subprocess
import time
import statistics
import csv
from pathlib import Path
import sys
import shutil

def create_directories():
    """创建结果目录"""
    base_dir = Path(__file__).parent.parent
    results_dir = base_dir / "results" / "lotus"
    
    for i in range(1, 4):
        dir_path = results_dir / str(i)
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"创建目录: {dir_path}")
    
    return results_dir

def run_python_query(py_file_path, output_dir, run_number):
    """运行单个Python查询并返回执行时间"""
    print(f"运行 {py_file_path} (第{run_number}次)")
    
    # 提取文件名（不含扩展名）
    query_name = Path(py_file_path).stem
    
    try:
        # 切换到queries/lotus目录，因为Python文件中的相对路径是基于该目录的
        original_cwd = os.getcwd()
        queries_dir = py_file_path.parent
        
        # 创建修改后的Python文件，将输出路径改为目标目录
        with open(py_file_path, 'r', encoding='utf-8') as f:
            py_content = f.read()
        
        # 替换输出文件路径
        modified_py_content = py_content.replace(
            f"'{query_name}_result.csv'", 
            f"'{output_dir / f'{query_name}_result.csv'}'"
        )
        
        # 创建临时Python文件
        temp_py_path = output_dir / f"temp_{query_name}.py"
        with open(temp_py_path, 'w', encoding='utf-8') as f:
            f.write(modified_py_content)
        
        # 切换到queries/lotus目录执行
        os.chdir(queries_dir)
        
        start_time = time.time()
        result = subprocess.run(
            [sys.executable, str(temp_py_path)],
            capture_output=True,
            text=True,
        )
        end_time = time.time()
        
        execution_time = end_time - start_time
        
        # 恢复原始工作目录
        os.chdir(original_cwd)
        
        if result.returncode == 0:
            print(f"  ✓ 成功完成，耗时: {execution_time:.2f}秒")
            # 检查输出文件是否生成
            output_file = output_dir / f"{query_name}_result.csv"
            if output_file.exists():
                print(f"  ✓ 结果文件已生成: {output_file}")
            else:
                print(f"  ⚠ 警告: 未找到预期的结果文件: {output_file}")
            return execution_time, True
        else:
            print(f"  ✗ 执行失败:")
            print(f"    stdout: {result.stdout}")
            print(f"    stderr: {result.stderr}")
            return execution_time, False
            
    except Exception as e:
        print(f"  ✗ 执行出错: {e}")
        return 0.0, False
    finally:
        # 恢复原始工作目录
        try:
            os.chdir(original_cwd)
        except:
            pass
        # 清理临时文件
        if 'temp_py_path' in locals() and temp_py_path.exists():
            temp_py_path.unlink()

def run_benchmark():
    """运行基准测试"""
    base_dir = Path(__file__).parent.parent
    queries_dir = base_dir / "queries" / "lotus"
    results_dir = create_directories()
    
    if not queries_dir.exists():
        print(f"错误: 查询目录不存在: {queries_dir}")
        return
    
    print(f"使用查询目录: {queries_dir}")
    
    # 获取所有Python文件
    py_files = ["q16.py", "q17.py", "q18.py"]
    if not py_files:
        print("未找到Python文件")
        return
    
    print(f"找到 {len(py_files)} 个Python文件")
    
    # 存储所有结果
    all_results = {}
    
    for py_file in py_files:
        query_name = Path(py_file).stem
        print(f"\n=== 处理查询: {query_name} ===")
        
        execution_times = []
        success_count = 0
        
        # 运行3次
        for run_num in range(1, 4):
            output_dir = results_dir / str(run_num)
            py_file_path = queries_dir / py_file
            exec_time, success = run_python_query(py_file_path, output_dir, run_num)
            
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

def check_dependencies():
    """检查必要的依赖"""
    try:
        import lotus
        print("✓ lotus库已安装")
    except ImportError:
        print("✗ 错误: 未找到lotus库")
        print("请安装lotus库: pip install lotus")
        return False
    
    try:
        import pandas as pd
        print("✓ pandas库已安装")
    except ImportError:
        print("✗ 错误: 未找到pandas库")
        print("请安装pandas库: pip install pandas")
        return False
    
    return True

if __name__ == "__main__":
    print("LOTUS基准测试脚本启动")
    print("=" * 50)
    
    # 检查依赖
    if not check_dependencies():
        sys.exit(1)
    
    # 检查数据文件是否存在
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir.parent.parent / "data" / "bird_datasets_parquet" / "social_media"
    
    required_files = [
        "twitter.parquet",
        "user.parquet", 
        "location.parquet"
    ]
    
    missing_files = []
    for file_name in required_files:
        file_path = data_dir / file_name
        if not file_path.exists():
            missing_files.append(str(file_path))
    
    if missing_files:
        print("✗ 错误: 缺少必要的数据文件:")
        for file_path in missing_files:
            print(f"  - {file_path}")
        print("请确保数据文件存在于正确位置")
        sys.exit(1)
    
    print("✓ 所有必要的数据文件都存在")
    
    try:
        run_benchmark()
    except KeyboardInterrupt:
        print("\n\n用户中断了基准测试")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n基准测试出现错误: {e}")
        sys.exit(1)
