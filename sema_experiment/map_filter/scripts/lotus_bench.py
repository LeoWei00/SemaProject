#!/usr/bin/env python3
"""
Lotus基准测试脚本
依次运行q11-q13.py文件，每个程序运行三次，记录平均执行时间
将执行结果输出到results/lotus下面的1,2,3文件夹中
"""

import os
import sys
import subprocess
import time
import pandas as pd
from pathlib import Path
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class LotusBenchmark:
    def __init__(self):
        self.script_dir = Path(__file__).parent
        self.project_root = self.script_dir.parent
        self.queries_dir = self.project_root / "queries" / "lotus"
        self.results_dir = self.project_root / "results" / "lotus"
        
        # 要测试的查询文件
        self.query_files = ['q11.py', 'q12.py', 'q13.py']
        
        # 运行次数
        self.num_runs = 3
        
        # 确保结果目录存在
        self._ensure_directories()
    
    def _ensure_directories(self):
        """确保所有必要的目录存在"""
        for i in range(1, self.num_runs + 1):
            run_dir = self.results_dir / str(i)
            run_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"确保目录存在: {run_dir}")
    
    def run_query(self, query_file, run_number):
        """运行单个查询文件"""
        query_path = self.queries_dir / query_file
        if not query_path.exists():
            logger.error(f"查询文件不存在: {query_path}")
            return None, None
        
        logger.info(f"开始运行 {query_file} (第{run_number}次)")
        
        start_time = time.time()
        
        try:
            # 切换到查询文件所在目录，确保相对路径正确
            original_cwd = os.getcwd()
            os.chdir(self.queries_dir)
            
            # 运行Python脚本
            result = subprocess.run(
                [sys.executable, query_file],
                capture_output=True,
                text=True,
            )
            
            end_time = time.time()
            execution_time = end_time - start_time
            
            if result.returncode == 0:
                logger.info(f"{query_file} 第{run_number}次运行成功，耗时: {execution_time:.2f}秒")
                
                # 查找生成的CSV文件
                csv_file = self._find_generated_csv(query_file)
                if csv_file:
                    # 将CSV文件复制到对应的结果目录
                    self._copy_result_file(csv_file, query_file, run_number)
                
                return execution_time, result.stdout
            else:
                logger.error(f"{query_file} 第{run_number}次运行失败: {result.stderr}")
                return None, result.stderr
                
        except subprocess.TimeoutExpired:
            logger.error(f"{query_file} 第{run_number}次运行超时")
            return None, "Timeout"
        except Exception as e:
            logger.error(f"{query_file} 第{run_number}次运行出错: {str(e)}")
            return None, str(e)
        finally:
            os.chdir(original_cwd)
    
    def _find_generated_csv(self, query_file):
        """查找查询生成的CSV文件"""
        # 根据查询文件名推断CSV文件名
        query_name = query_file.replace('.py', '')
        possible_csv_names = [
            f"{query_name}_result.csv",
            f"q{query_name[2:]}_result.csv",  # 修改为q11, q12, q13格式
            "result.csv"
        ]
        
        for csv_name in possible_csv_names:
            csv_path = self.queries_dir / csv_name
            if csv_path.exists():
                return csv_path
        
        # 如果没找到，列出目录中的所有CSV文件
        csv_files = list(self.queries_dir.glob("*.csv"))
        if csv_files:
            logger.warning(f"在 {self.queries_dir} 中找到CSV文件: {[f.name for f in csv_files]}")
            return csv_files[0]  # 返回第一个找到的CSV文件
        
        return None
    
    def _copy_result_file(self, source_csv, query_file, run_number):
        """将结果文件复制到对应的结果目录"""
        try:
            target_dir = self.results_dir / str(run_number)
            target_file = target_dir / f"{query_file.replace('.py', '_result.csv')}"
            
            # 读取并保存CSV文件
            df = pd.read_csv(source_csv)
            df.to_csv(target_file, index=False)
            
            logger.info(f"结果文件已保存到: {target_file}")
            
            # 删除原始CSV文件（可选）
            source_csv.unlink()
            
        except Exception as e:
            logger.error(f"复制结果文件失败: {str(e)}")
    
    def run_benchmark(self):
        """运行完整的基准测试"""
        logger.info("开始Lotus基准测试")
        logger.info(f"测试查询: {self.query_files}")
        logger.info(f"每个查询运行次数: {self.num_runs}")
        
        # 存储所有结果
        all_results = {}
        
        for query_file in self.query_files:
            logger.info(f"\n{'='*50}")
            logger.info(f"开始测试 {query_file}")
            logger.info(f"{'='*50}")
            
            query_results = {
                'times': [],
                'successful_runs': 0,
                'failed_runs': 0,
                'errors': []
            }
            
            for run_num in range(1, self.num_runs + 1):
                execution_time, output = self.run_query(query_file, run_num)
                
                if execution_time is not None:
                    query_results['times'].append(execution_time)
                    query_results['successful_runs'] += 1
                else:
                    query_results['failed_runs'] += 1
                    query_results['errors'].append(f"Run {run_num}: {output}")
            
            # 计算统计信息
            if query_results['times']:
                query_results['avg_time'] = sum(query_results['times']) / len(query_results['times'])
                query_results['min_time'] = min(query_results['times'])
                query_results['max_time'] = max(query_results['times'])
            else:
                query_results['avg_time'] = None
                query_results['min_time'] = None
                query_results['max_time'] = None
            
            all_results[query_file] = query_results
            
            # 输出该查询的统计信息
            logger.info(f"\n{query_file} 统计信息:")
            logger.info(f"  成功运行: {query_results['successful_runs']}/{self.num_runs}")
            if query_results['avg_time'] is not None:
                logger.info(f"  平均时间: {query_results['avg_time']:.2f}秒")
                logger.info(f"  最短时间: {query_results['min_time']:.2f}秒")
                logger.info(f"  最长时间: {query_results['max_time']:.2f}秒")
            if query_results['errors']:
                logger.info(f"  错误信息: {query_results['errors']}")
        
        # 生成总结报告
        self._generate_summary_report(all_results)
        
        # 生成CSV结果文件
        self._generate_csv_report(all_results)
        
        logger.info("\n基准测试完成!")
    
    def _generate_summary_report(self, all_results):
        """生成总结报告"""
        report_file = self.results_dir / "benchmark_summary.txt"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("Lotus基准测试总结报告\n")
            f.write("=" * 50 + "\n\n")
            
            for query_file, results in all_results.items():
                f.write(f"查询文件: {query_file}\n")
                f.write(f"  成功运行: {results['successful_runs']}/{self.num_runs}\n")
                
                if results['avg_time'] is not None:
                    f.write(f"  平均时间: {results['avg_time']:.2f}秒\n")
                    f.write(f"  最短时间: {results['min_time']:.2f}秒\n")
                    f.write(f"  最长时间: {results['max_time']:.2f}秒\n")
                    f.write(f"  所有运行时间: {[f'{t:.2f}s' for t in results['times']]}\n")
                else:
                    f.write("  所有运行都失败了\n")
                
                if results['errors']:
                    f.write(f"  错误信息:\n")
                    for error in results['errors']:
                        f.write(f"    - {error}\n")
                
                f.write("\n")
        
        logger.info(f"总结报告已保存到: {report_file}")
    
    def _generate_csv_report(self, all_results):
        """生成CSV格式的结果报告"""
        csv_data = []
        
        for query_file, results in all_results.items():
            # 提取查询编号（q11, q12, q13）
            query_num = query_file.replace('.py', '')
            
            row = {
                'query': query_num,
                'successful_runs': results['successful_runs'],
                'failed_runs': results['failed_runs'],
                'avg_time_seconds': results['avg_time'] if results['avg_time'] is not None else None,
                'min_time_seconds': results['min_time'] if results['min_time'] is not None else None,
                'max_time_seconds': results['max_time'] if results['max_time'] is not None else None,
                'run1_time_seconds': results['times'][0] if len(results['times']) > 0 else None,
                'run2_time_seconds': results['times'][1] if len(results['times']) > 1 else None,
                'run3_time_seconds': results['times'][2] if len(results['times']) > 2 else None,
                'success_rate': f"{results['successful_runs']}/{self.num_runs}",
                'has_errors': len(results['errors']) > 0
            }
            
            csv_data.append(row)
        
        # 创建DataFrame并保存为CSV
        df = pd.DataFrame(csv_data)
        csv_file = self.results_dir / "lotus_bench.csv"
        df.to_csv(csv_file, index=False, float_format='%.2f')
        
        logger.info(f"CSV结果文件已保存到: {csv_file}")
        
        # 打印CSV内容预览
        logger.info("\nCSV结果预览:")
        logger.info(df.to_string(index=False))

def main():
    """主函数"""
    benchmark = LotusBenchmark()
    benchmark.run_benchmark()

if __name__ == "__main__":
    main()
