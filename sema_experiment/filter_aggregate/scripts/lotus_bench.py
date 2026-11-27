#!/usr/bin/env python3
import subprocess
import time
import os
import sys
from pathlib import Path

def run_script(script_path, output_dir, run_number):
    """运行单个脚本并记录时间"""
    print(f"运行 {script_path} (第 {run_number} 次)")
    
    start_time = time.time()
    
    try:
        # 切换到脚本所在目录
        script_dir = os.path.dirname(script_path)
        result = subprocess.run(
            [sys.executable, os.path.basename(script_path)],
            cwd=script_dir,
            capture_output=True,
            text=True,
            timeout=300  # 5分钟超时
        )
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        if result.returncode == 0:
            print(f"  成功完成，耗时: {execution_time:.2f} 秒")
            
            # 移动结果文件到输出目录
            script_name = os.path.splitext(os.path.basename(script_path))[0]
            result_file = f"{script_name}_result.csv"
            
            if os.path.exists(os.path.join(script_dir, result_file)):
                # 确保输出目录存在
                os.makedirs(output_dir, exist_ok=True)
                
                # 复制结果文件到输出目录
                import shutil
                shutil.copy2(
                    os.path.join(script_dir, result_file),
                    os.path.join(output_dir, result_file)
                )
                print(f"  结果已保存到: {os.path.join(output_dir, result_file)}")
            else:
                print(f"  警告: 未找到结果文件 {result_file}")
            
            return execution_time, None
        else:
            print(f"  运行失败，返回码: {result.returncode}")
            print(f"  错误输出: {result.stderr}")
            return None, f"运行失败: {result.stderr}"
            
    except subprocess.TimeoutExpired:
        print(f"  运行超时 (超过5分钟)")
        return None, "运行超时"
    except Exception as e:
        print(f"  运行出错: {str(e)}")
        return None, str(e)

def main():
    # 脚本路径
    base_dir = Path(__file__).parent.parent
    queries_dir = base_dir / "queries" / "lotus"
    results_base_dir = base_dir / "results" / "lotus"
    
    # 要运行的脚本
    scripts = ["q19.py", "q20.py"]
    
    # 运行次数
    num_runs = 3
    
    print("开始运行 Lotus 基准测试")
    print("=" * 50)
    
    for script in scripts:
        script_path = queries_dir / script
        if not script_path.exists():
            print(f"错误: 脚本文件不存在 {script_path}")
            continue
            
        print(f"\n处理脚本: {script}")
        print("-" * 30)
        
        execution_times = []
        errors = []
        
        # 运行指定次数
        for run_num in range(1, num_runs + 1):
            output_dir = results_base_dir / str(run_num)
            exec_time, error = run_script(str(script_path), str(output_dir), run_num)
            
            if exec_time is not None:
                execution_times.append(exec_time)
            else:
                errors.append(f"第 {run_num} 次运行: {error}")
        
        # 计算统计信息
        if execution_times:
            avg_time = sum(execution_times) / len(execution_times)
            min_time = min(execution_times)
            max_time = max(execution_times)
            
            print(f"\n{script} 运行统计:")
            print(f"  成功运行次数: {len(execution_times)}/{num_runs}")
            print(f"  平均时间: {avg_time:.2f} 秒")
            print(f"  最短时间: {min_time:.2f} 秒")
            print(f"  最长时间: {max_time:.2f} 秒")
            
            # 保存时间统计到文件
            stats_file = results_base_dir / f"{script}_stats.txt"
            with open(stats_file, 'w') as f:
                f.write(f"脚本: {script}\n")
                f.write(f"运行次数: {len(execution_times)}/{num_runs}\n")
                f.write(f"平均时间: {avg_time:.2f} 秒\n")
                f.write(f"最短时间: {min_time:.2f} 秒\n")
                f.write(f"最长时间: {max_time:.2f} 秒\n")
                f.write(f"所有运行时间: {execution_times}\n")
                if errors:
                    f.write(f"错误信息:\n")
                    for error in errors:
                        f.write(f"  {error}\n")
            
            print(f"  统计信息已保存到: {stats_file}")
        else:
            print(f"\n{script} 所有运行都失败了")
            if errors:
                print("错误信息:")
                for error in errors:
                    print(f"  {error}")
    
    print("\n" + "=" * 50)
    print("基准测试完成")

if __name__ == "__main__":
    main()
