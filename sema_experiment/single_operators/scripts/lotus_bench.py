#!/usr/bin/env python3
"""
Script to run lotus queries multiple times and calculate average execution time.
Each query is run 3 times and results are saved to results/sema/1, results/sema/2, results/sema/3 directories.
Statistics are saved to results/lotus_bench.csv.
"""

import os
import subprocess
import time
import statistics
import sys
import csv
from pathlib import Path

# Configuration
QUERIES_DIR = "/home/qikangkang/DuckDB-S/sema_experiment/single_operators/queries/lotus"
RESULTS_BASE_DIR = "/home/qikangkang/DuckDB-S/sema_experiment/single_operators/results/sema"
BENCHMARK_CSV = "/home/qikangkang/DuckDB-S/sema_experiment/single_operators/results/lotus_bench.csv"

def run_query(query_file, run_number):
    """
    Run a single lotus query and return execution time and output.
    
    Args:
        query_file: Path to the Python query file
        run_number: Which run this is (1, 2, or 3)
    
    Returns:
        tuple: (execution_time, success, output)
    """
    try:
        # Change to the directory containing the query file
        query_dir = os.path.dirname(query_file)
        query_name = os.path.basename(query_file)
        
        # Start timing
        start_time = time.time()
        
        # Run the Python query
        result = subprocess.run(
            [sys.executable, query_name],
            cwd=query_dir,
            capture_output=True,
            text=True,
            timeout=600  # 10 minute timeout for lotus queries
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
        return 600.0, False, "Query timed out"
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
    results_dir = os.path.join(RESULTS_BASE_DIR, str(run_number))
    os.makedirs(results_dir, exist_ok=True)
    
    # Check if result CSV file was created and copy it
    csv_file = os.path.join(QUERIES_DIR, f"{query_name}_result.csv")
    if os.path.exists(csv_file):
        import shutil
        dest_csv = os.path.join(results_dir, f"{query_name}_result.csv")
        shutil.copy2(csv_file, dest_csv)
        print(f"    ✓ Result CSV saved to {dest_csv}")

def main():
    """Main function to run all lotus queries."""
    print("Starting lotus query benchmark...")
    print(f"Queries directory: {QUERIES_DIR}")
    print(f"Results directory: {RESULTS_BASE_DIR}")
    print("-" * 50)
    
    # Find all Python query files
    query_files = []
    for i in range(1, 2):  # q1.py to q5.py
        query_file = os.path.join(QUERIES_DIR, f"q{i}.py")
        if os.path.exists(query_file):
            query_files.append((f"q{i}", query_file))
        else:
            print(f"Warning: Query file {query_file} not found, skipping...")
    
    if not query_files:
        print("No query files found!")
        sys.exit(1)
    
    # Store all benchmark results
    benchmark_results = []
    
    # Process each query
    for query_name, query_file in query_files:
        print(f"\nProcessing {query_name}...")
        
        execution_times = []
        successful_runs = 0
        
        # Run each query 3 times
        for run_number in range(1, 4):
            print(f"  Run {run_number}/3...")
            
            execution_time, success, output = run_query(query_file, run_number)
            
            # Save individual run results
            save_results(query_name, run_number, execution_time, success, output)
            
            if success:
                execution_times.append(execution_time)
                successful_runs += 1
                print(f"    ✓ Completed in {execution_time:.4f} seconds")
            else:
                print(f"    ✗ Failed after {execution_time:.4f} seconds")
        
        # Calculate and save average time
        if execution_times:
            avg_time = statistics.mean(execution_times)
            std_time = statistics.stdev(execution_times) if len(execution_times) > 1 else 0.0
            print(f"  Average execution time: {avg_time:.4f} seconds ({successful_runs}/3 successful runs)")
            
            # Store results for CSV
            benchmark_results.append({
                'query': query_name,
                'run1_time': execution_times[0] if len(execution_times) > 0 else None,
                'run2_time': execution_times[1] if len(execution_times) > 1 else None,
                'run3_time': execution_times[2] if len(execution_times) > 2 else None,
                'avg_time': avg_time,
                'std_time': std_time,
                'successful_runs': successful_runs,
                'total_runs': 3
            })
        else:
            print(f"  ✗ All runs failed for {query_name}")
            # Still add to results with None values
            benchmark_results.append({
                'query': query_name,
                'run1_time': None,
                'run2_time': None,
                'run3_time': None,
                'avg_time': None,
                'std_time': None,
                'successful_runs': 0,
                'total_runs': 3
            })
    
    # Save benchmark results to CSV
    print(f"\nSaving benchmark statistics to {BENCHMARK_CSV}...")
    os.makedirs(os.path.dirname(BENCHMARK_CSV), exist_ok=True)
    
    with open(BENCHMARK_CSV, 'w', newline='') as csvfile:
        fieldnames = ['query', 'run1_time', 'run2_time', 'run3_time', 'avg_time', 'std_time', 'successful_runs', 'total_runs']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for result in benchmark_results:
            writer.writerow(result)
    
    print(f"✓ Benchmark statistics saved to {BENCHMARK_CSV}")
    
    print("\n" + "=" * 50)
    print("Lotus benchmark completed!")
    print(f"Results saved to: {RESULTS_BASE_DIR}")
    print(f"Statistics saved to: {BENCHMARK_CSV}")

if __name__ == "__main__":
    main()
