#!/usr/bin/env python3
"""
Batch benchmark script for testing different batch_size and voting_rounds configurations
on semantic queries in DuckDB-S.
"""

import os
import sys
import subprocess
import time
import csv
import json
import re
from datetime import datetime
from pathlib import Path
import statistics

class BatchBenchmark:
    def __init__(self):
        # 使用固定的目录路径
        self.base_dir = Path("/home/qikangkang/DuckDB-S/sema_experiment/multiple_filters")
        self.queries_dir = self.base_dir / "queries" / "sema"
        self.results_dir = self.base_dir / "results"
        self.batch_results_dir = self.results_dir / "batch"
        self.duckdb_path = Path("/home/qikangkang/DuckDB-S/build/release/duckdb")
        self.data_dir = "/home/qikangkang/DuckDB-S/data/bird"
        
        # 查询与数据库的映射关系
        self.query_db_mapping = {
            "q6": "coinmarketcap.duckdb",
            "q7": "app_store.duckdb", 
            "q8": "app_store.duckdb",
            "q9": "social_media.duckdb",
            "q10": "movies_4.duckdb"
        }
        
        # Test configurations
        # batch_size=1时只测试voting_rounds=1
        # 其他batch_size测试特定组合
        self.test_configs = [
            (1, 1),   # batch_size=1, voting_rounds=1
            (8, 1),   # batch_size=8, voting_rounds=1
            (8, 3),   # batch_size=8, voting_rounds=3
            (12, 1),   # batch_size=16, voting_rounds=1
            (12, 3),   # batch_size=16, voting_rounds=3
            (16, 1),   # batch_size=16, voting_rounds=1
            (16, 3),   # batch_size=16, voting_rounds=3
        ]
        self.runs_per_config = 3
        
        # Cost calculation parameters (simplified model)
        self.cost_per_call = 0.001  # $0.001 per sem_filter call
        
        # Create necessary directories
        self._create_directories()
        
    def _create_directories(self):
        """Create necessary result directories"""
        for i in range(1, 4):
            (self.batch_results_dir / str(i)).mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
    def _get_sql_files(self):
        """Get all SQL files from the sema queries directory"""
        sql_files = []
        if self.queries_dir.exists():
            for file in self.queries_dir.glob("*.sql"):
                sql_files.append(file)
        return sorted(sql_files)
    
    def _run_query_with_config(self, sql_file, batch_size, voting_rounds, run_id):
        """Run a single query with specific batch_size and voting_rounds configuration"""
        print(f"Running {sql_file.name} with batch_size={batch_size}, voting_rounds={voting_rounds}, run={run_id}")
        
        # Get the database file for this query
        query_name = sql_file.stem
        db_file = self.query_db_mapping.get(query_name)
        if not db_file:
            print(f"Error: No database mapping found for query {query_name}")
            return {
                'success': False,
                'execution_time': 0,
                'stdout': '',
                'stderr': f'No database mapping for {query_name}',
                'profile': {},
                'csv_output': '',
                'csv_file_path': ''
            }
        
        db_path = os.path.join(self.data_dir, db_file)
        if not os.path.exists(db_path):
            print(f"Error: Database file not found: {db_path}")
            return {
                'success': False,
                'execution_time': 0,
                'stdout': '',
                'stderr': f'Database file not found: {db_path}',
                'profile': {},
                'csv_output': '',
                'csv_file_path': ''
            }
        
        # Read the original query
        with open(sql_file, 'r', encoding='utf-8') as f:
            original_query = f.read()
        
        # Define output CSV file path
        csv_output_file = self.batch_results_dir / f"{run_id}" / f"output_{query_name}_batch{batch_size}_voting{voting_rounds}_run{run_id}.csv"
        
        # Modify query to output to the specific CSV file
        # Replace the TO 'filename' part with our output file path
        import re
        modified_query = re.sub(r"TO '[^']*'", f"TO '{csv_output_file}'", original_query)
        
        # Create DuckDB script with configuration and profiling
        script_content = f"""
-- Set configuration
SET semantic_batch_size = {batch_size};
SET semantic_voting_rounds = {voting_rounds};

-- Enable profiling with detailed information
PRAGMA enable_profiling='json';
PRAGMA profiling_output='{self.batch_results_dir}/{run_id}/profile_{query_name}_batch{batch_size}_voting{voting_rounds}_run{run_id}.json';

-- Execute the modified query
{modified_query}
"""
        
        script_path = self.batch_results_dir / f"{run_id}" / f"temp_script_{sql_file.stem}_batch{batch_size}_voting{voting_rounds}_run{run_id}.sql"
        script_path.write_text(script_content)
        
        # Run DuckDB with the database file and script
        start_time = time.time()
        try:
            result = subprocess.run(
                [str(self.duckdb_path), db_path, "-c", f".read {script_path}"],
                capture_output=True,
                text=True,
            )
            end_time = time.time()
            
            execution_time = end_time - start_time
            
            # Parse profile results
            profile_file = self.batch_results_dir / f"{run_id}" / f"profile_{query_name}_batch{batch_size}_voting{voting_rounds}_run{run_id}.json"
            profile_data = self._parse_profile(profile_file)
            
            # Read CSV output if it exists
            csv_output = ''
            if csv_output_file.exists():
                with open(csv_output_file, 'r', encoding='utf-8') as f:
                    csv_output = f.read()
            
            # Clean up temp script
            script_path.unlink()
            
            return {
                'success': result.returncode == 0,
                'execution_time': execution_time,
                'stdout': result.stdout,
                'stderr': result.stderr,
                'profile': profile_data,
                'csv_output': csv_output,
                'csv_file_path': str(csv_output_file)
            }
            
        except subprocess.TimeoutExpired:
            return {
                'success': False,
                'execution_time': 300,
                'stdout': '',
                'stderr': 'Query timed out after 5 minutes',
                'profile': {},
                'csv_output': '',
                'csv_file_path': ''
            }
        except Exception as e:
            return {
                'success': False,
                'execution_time': 0,
                'stdout': '',
                'stderr': str(e),
                'profile': {},
                'csv_output': '',
                'csv_file_path': ''
            }
    
    def _parse_profile(self, profile_file):
        """Parse DuckDB profile JSON to extract detailed operator statistics"""
        if not profile_file.exists():
            return {}
            
        try:
            with open(profile_file, 'r') as f:
                profile_data = json.load(f)
            
            # Extract detailed operator statistics
            operator_stats = {
                'sem_filter': {
                    'call_count': 0,
                    'total_time': 0,
                    'avg_time': 0,
                    'min_time': float('inf'),
                    'max_time': 0
                },
                'all_operators': [],
                'total_execution_time': 0,
                'query_plan': []
            }
            
            def extract_operator_stats(node, depth=0):
                if 'name' in node:
                    operator_name = node['name']
                    operator_info = {
                        'name': operator_name,
                        'depth': depth,
                        'timing': node.get('timing', {}),
                        'cardinality': node.get('cardinality', 0),
                        'children_count': len(node.get('children', []))
                    }
                    
                    # Add to all operators list
                    operator_stats['all_operators'].append(operator_info)
                    
                    # Track sem_filter specifically
                    if 'sem_filter' in operator_name.lower():
                        operator_stats['sem_filter']['call_count'] += 1
                        if 'timing' in node and 'total' in node['timing']:
                            total_time = node['timing']['total']
                            operator_stats['sem_filter']['total_time'] += total_time
                            operator_stats['sem_filter']['min_time'] = min(operator_stats['sem_filter']['min_time'], total_time)
                            operator_stats['sem_filter']['max_time'] = max(operator_stats['sem_filter']['max_time'], total_time)
                    
                    # Track total execution time
                    if 'timing' in node and 'total' in node['timing']:
                        operator_stats['total_execution_time'] += node['timing']['total']
                
                # Add to query plan
                plan_entry = {
                    'name': node.get('name', 'Unknown'),
                    'type': node.get('type', 'Unknown'),
                    'timing': node.get('timing', {}),
                    'cardinality': node.get('cardinality', 0),
                    'depth': depth
                }
                operator_stats['query_plan'].append(plan_entry)
                
                if 'children' in node:
                    for child in node['children']:
                        extract_operator_stats(child, depth + 1)
            
            if 'query' in profile_data:
                extract_operator_stats(profile_data['query'])
            
            # Calculate average time for sem_filter
            if operator_stats['sem_filter']['call_count'] > 0:
                operator_stats['sem_filter']['avg_time'] = operator_stats['sem_filter']['total_time'] / operator_stats['sem_filter']['call_count']
            else:
                operator_stats['sem_filter']['min_time'] = 0
            
            return operator_stats
            
        except Exception as e:
            print(f"Error parsing profile file {profile_file}: {e}")
            return {}
    
    def _calculate_cost(self, call_count):
        """Calculate cost based on call count (simplified cost model)"""
        # Simple cost model based on number of calls
        return call_count * self.cost_per_call
    
    def run_benchmark(self):
        """Run the complete benchmark suite"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_summary = []
        
        sql_files = self._get_sql_files()
        if not sql_files:
            print("No SQL files found in queries/sema directory")
            return
        
        print(f"Found {len(sql_files)} SQL files to test")
        print(f"Testing {len(self.test_configs)} specific configurations")
        print(f"Total runs: {len(self.test_configs) * self.runs_per_config}")
        
        total_configs = len(self.test_configs)
        current_config = 0
        
        for batch_size, voting_rounds in self.test_configs:
            current_config += 1
            print(f"\n=== Configuration {current_config}/{total_configs}: batch_size={batch_size}, voting_rounds={voting_rounds} ===")
            
            config_results = {
                'batch_size': batch_size,
                'voting_rounds': voting_rounds,
                'query_results': {},
                'all_runs': []  # Store all run data for CSV output
            }
            
            for sql_file in sql_files:
                query_name = sql_file.stem
                print(f"\nTesting query: {query_name}")
                
                # Run multiple times for averaging
                run_results = []
                for run_id in range(1, self.runs_per_config + 1):
                    result = self._run_query_with_config(sql_file, batch_size, voting_rounds, run_id)
                    run_results.append(result)
                    
                    # Store run data for CSV output
                    config_results['all_runs'].append({
                        'query_name': query_name,
                        'run_id': run_id,
                        'execution_time': result['execution_time'],
                        'success': result['success'],
                        'csv_output': result['csv_output'],
                        'csv_file_path': result['csv_file_path'],
                        'profile': result['profile']
                    })
                    
                    if result['success']:
                        print(f"  Run {run_id}: {result['execution_time']:.2f}s")
                    else:
                        print(f"  Run {run_id}: FAILED - {result['stderr']}")
                
                # Calculate averages for successful runs
                successful_runs = [r for r in run_results if r['success']]
                if successful_runs:
                    avg_execution_time = statistics.mean([r['execution_time'] for r in successful_runs])
                    avg_call_count = statistics.mean([r['profile'].get('sem_filter', {}).get('call_count', 0) for r in successful_runs])
                    avg_cost = self._calculate_cost(avg_call_count)
                    
                    # Calculate detailed sem_filter statistics
                    sem_filter_stats = {
                        'avg_total_time': statistics.mean([r['profile'].get('sem_filter', {}).get('total_time', 0) for r in successful_runs]),
                        'avg_avg_time': statistics.mean([r['profile'].get('sem_filter', {}).get('avg_time', 0) for r in successful_runs]),
                        'min_time': min([r['profile'].get('sem_filter', {}).get('min_time', 0) for r in successful_runs]),
                        'max_time': max([r['profile'].get('sem_filter', {}).get('max_time', 0) for r in successful_runs])
                    }
                    
                    config_results['query_results'][query_name] = {
                        'avg_execution_time': avg_execution_time,
                        'avg_call_count': avg_call_count,
                        'avg_cost': avg_cost,
                        'sem_filter_stats': sem_filter_stats,
                        'successful_runs': len(successful_runs),
                        'total_runs': len(run_results)
                    }
                else:
                    config_results['query_results'][query_name] = {
                        'avg_execution_time': 0,
                        'avg_call_count': 0,
                        'avg_cost': 0,
                        'sem_filter_stats': {},
                        'successful_runs': 0,
                        'total_runs': len(run_results)
                    }
            
            results_summary.append(config_results)
        
        # Save results to batch directories
        self._save_batch_results(results_summary, timestamp)
        
        # Save summary results
        self._save_summary_results(results_summary, timestamp)
        
        print(f"\n=== Benchmark completed ===")
        print(f"Results saved with timestamp: {timestamp}")
    
    def _save_batch_results(self, results, timestamp):
        """Save batch results: CSV file with query outputs and JSON file with profile data"""
        for config in results:
            batch_size = config['batch_size']
            voting_rounds = config['voting_rounds']
            
            # Save to each run directory (1, 2, 3)
            for run_id in range(1, 4):
                run_dir = self.batch_results_dir / str(run_id)
                
                # Create CSV file with all query outputs for this configuration
                csv_file = run_dir / f"results_batch{batch_size}_voting{voting_rounds}_run{run_id}.csv"
                self._save_csv_results(config, run_id, csv_file, timestamp)
                
                # Create JSON file with profile data for this configuration
                json_file = run_dir / f"profile_batch{batch_size}_voting{voting_rounds}_run{run_id}.json"
                self._save_json_profile(config, run_id, json_file, timestamp)
    
    def _save_csv_results(self, config, run_id, csv_file, timestamp):
        """Save CSV results for a specific run"""
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Write header
            writer.writerow(['query_name', 'run_id', 'execution_time', 'success', 'csv_output', 'csv_file_path', 'timestamp'])
            
            # Write data for this run
            for run_data in config['all_runs']:
                if run_data['run_id'] == run_id:
                    writer.writerow([
                        run_data['query_name'],
                        run_data['run_id'],
                        run_data['execution_time'],
                        run_data['success'],
                        run_data['csv_output'].replace('\n', '\\n'),  # Escape newlines
                        run_data['csv_file_path'],
                        timestamp
                    ])
    
    def _save_json_profile(self, config, run_id, json_file, timestamp):
        """Save JSON profile data for a specific run"""
        profile_data = {
            'batch_size': config['batch_size'],
            'voting_rounds': config['voting_rounds'],
            'run_id': run_id,
            'timestamp': timestamp,
            'queries': []
        }
        
        # Collect profile data for this run
        for run_data in config['all_runs']:
            if run_data['run_id'] == run_id:
                query_profile = {
                    'query_name': run_data['query_name'],
                    'execution_time': run_data['execution_time'],
                    'success': run_data['success'],
                    'profile': run_data['profile']
                }
                profile_data['queries'].append(query_profile)
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(profile_data, f, indent=2, ensure_ascii=False)
    
    def _save_summary_results(self, results, timestamp):
        """Save summary results to a single CSV file"""
        summary_file = self.results_dir / f"batch_benchmark_summary_{timestamp}.csv"
        
        with open(summary_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'batch_size', 'voting_rounds', 'query_name', 
                'avg_execution_time', 'avg_call_count', 'avg_cost', 
                'sem_filter_avg_total_time', 'sem_filter_avg_avg_time', 
                'sem_filter_min_time', 'sem_filter_max_time',
                'successful_runs', 'total_runs', 'timestamp'
            ])
            
            for config in results:
                batch_size = config['batch_size']
                voting_rounds = config['voting_rounds']
                
                for query_name, query_data in config['query_results'].items():
                    sem_stats = query_data.get('sem_filter_stats', {})
                    writer.writerow([
                        batch_size, voting_rounds, query_name,
                        query_data['avg_execution_time'],
                        query_data['avg_call_count'],
                        query_data['avg_cost'],
                        sem_stats.get('avg_total_time', 0),
                        sem_stats.get('avg_avg_time', 0),
                        sem_stats.get('min_time', 0),
                        sem_stats.get('max_time', 0),
                        query_data['successful_runs'],
                        query_data['total_runs'],
                        timestamp
                    ])
        
        print(f"Summary results saved to: {summary_file}")

def main():
    # 检查必要的目录是否存在
    base_dir = "/home/qikangkang/DuckDB-S/sema_experiment/multiple_filters"
    if not os.path.exists(base_dir):
        print(f"Error: Directory {base_dir} does not exist")
        sys.exit(1)
    
    benchmark = BatchBenchmark()
    benchmark.run_benchmark()

if __name__ == "__main__":
    main()
