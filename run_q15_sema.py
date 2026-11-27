import hashlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SEMA = Path.home() / 'Sema'
EXECUTABLE = SEMA / 'build/release/duckdb'
ARCHIVE = SEMA / 'sema_experiment/map_map'
QUERY = ARCHIVE / 'queries/sema/q15.sql'
LABELS = ARCHIVE / 'labels/q15_label.csv'
EVALUATOR = ARCHIVE / 'results/calculate_metrics.py'
DATABASE = ROOT / 'data/duckdb/movies_4.duckdb'
METRICS = ['subset_accuracy', 'micro_f1', 'macro_f1', 'jaccard_micro', 'jaccard_macro']
NUM_RUNS = 3
MODEL = 'openrouter/google/gemma-3-12b-it'
URL = 'http://127.0.0.1:4000/v1/chat/completions'


def utc_now():
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def sql_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def load_evaluator():
    spec = importlib.util.spec_from_file_location('sema_original_metrics', EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_ids(predictions, labels):
    for name, frame in [('predictions', predictions), ('reference', labels)]:
        if len(frame) != 641 or not frame['movie_id'].is_unique or frame['movie_id'].isna().any():
            raise ValueError(f'{name}: expected 641 unique non-null movie IDs, got {len(frame)} rows')
    if set(predictions['movie_id']) != set(labels['movie_id']):
        raise ValueError('Movie IDs do not match reference labels')


def evaluate(predictions, labels, evaluator, out):
    verify_ids(predictions, labels)
    merged = pd.merge(labels, predictions, on='movie_id', suffixes=('_true', '_pred'), validate='one_to_one')
    cats = evaluator.Q15_CATEGORIES
    y_true = [evaluator.parse_multilabel(x, cats) for x in merged['categories_true']]
    y_pred = [evaluator.parse_multilabel(x, cats) for x in merged['categories_pred']]
    valid = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) if len(t) > 0 and len(p) > 0]
    if not valid:
        raise ValueError('No valid classification pairs')
    valid_set = set(valid)
    merged.iloc[[i for i in range(len(merged)) if i not in valid_set]].to_csv(out / 'excluded_records.csv', index=False)
    scores = evaluator.calculate_multilabel_metrics([y_true[i] for i in valid], [y_pred[i] for i in valid], cats)
    return {**{name: float(scores[name]) for name in METRICS},
            'evaluated_movies': len(valid), 'excluded_movies': len(merged) - len(valid)}


def run_sql(sql, cwd, key):
    result = subprocess.run([str(EXECUTABLE), '-readonly', '-bail', str(DATABASE)], input=sql,  # noqa: PLW1510
                            text=True, encoding='utf-8', errors='replace', cwd=cwd, capture_output=True)
    return result.returncode, result.stdout.replace(key, '[REDACTED]'), result.stderr.replace(key, '[REDACTED]')


def main():
    key = os.environ.get('LITELLM_MASTER_KEY')
    if not key:
        key = (Path.home() / '.sema_proxy_key').read_text(encoding='utf-8').strip()
    if not key:
        raise RuntimeError('Missing local LiteLLM master key')
    for path in (EXECUTABLE, QUERY, LABELS, EVALUATOR, DATABASE):
        if not path.is_file():
            raise FileNotFoundError(path)
    labels = pd.read_csv(LABELS)
    verify_ids(labels, labels)
    evaluator = load_evaluator()
    query = QUERY.read_text(encoding='utf-8')
    settings = (f"SET llm_model = 'default';\nSET llm_url = {sql_quote(URL)};\n"
                f"SET llm_api_key = {sql_quote(key)};\n")
    batch = ROOT / 'reproduction_results/sema' / datetime.now(timezone.utc).strftime('q15_3runs_%Y%m%dT%H%M%S_%fZ')  # noqa: UP017
    batch.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(['git', '-C', str(SEMA), 'rev-parse', 'HEAD'], text=True).strip()
    version = subprocess.check_output([str(EXECUTABLE), '--version'], text=True).strip()
    write_json(batch / 'configuration.json', {
        'model': MODEL, 'proxy_model_alias': 'default', 'proxy_url': URL,
        'proxy_configured_temperature': 0.0, 'effective_request_temperature_verified': False,
        'provider_routing': 'OpenRouter default (not pinned)', 'runs': NUM_RUNS,
        'expected_movies': 641, 'sema_commit': commit, 'duckdb_version': version,
        'query_sha256': hashlib.sha256(QUERY.read_bytes()).hexdigest(),
        'labels_sha256': hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        'evaluator_sha256': hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
        'versions': {name: importlib.metadata.version(name) for name in ('litellm', 'pandas', 'numpy', 'scikit-learn')},
        'database': str(DATABASE), 'query': str(QUERY), 'reference_file': str(LABELS),
        'evaluation_file': str(EVALUATOR), 'fresh_process_per_run': True,
        'usage_note': 'Per-run API usage and billing are not collected by this script.'})
    print(f'Results directory: {batch}', flush=True)
    preflight = """COPY (SELECT movie.movie_id FROM movie SEMI JOIN
        (SELECT pc.movie_id FROM production_country pc JOIN country c
        ON pc.country_id = c.country_id AND c.country_iso_code = 'US') pc
        ON movie.movie_id = pc.movie_id AND (movie.release_date BETWEEN '2000-01-01' AND '2015-12-31')
        AND movie.vote_average > 6.0 AND length(overview) < 255)
        TO 'eligible_movies.csv' WITH (FORMAT CSV, HEADER);"""
    code, stdout, stderr = run_sql(preflight, batch, key)
    (batch / 'preflight.log').write_text(stdout + '\n' + stderr, encoding='utf-8')
    if code != 0 or not (batch / 'eligible_movies.csv').is_file():
        raise RuntimeError(f'Preflight failed; see {batch / "preflight.log"}')
    verify_ids(pd.read_csv(batch / 'eligible_movies.csv'), labels)
    print('Eligible movies: 641; reference IDs match.', flush=True)
    rows = []
    for run in range(1, NUM_RUNS + 1):
        out = batch / str(run)
        out.mkdir()
        print(f'\n=== Run {run}/{NUM_RUNS} ===', flush=True)
        started = utc_now()
        start = time.perf_counter()
        code, stdout, stderr = run_sql(settings + query + '\n', out, key)
        elapsed = time.perf_counter() - start
        (out / 'stdout.log').write_text(stdout, encoding='utf-8')
        (out / 'stderr.log').write_text(stderr, encoding='utf-8')
        result = out / 'q15_result.csv'
        completed = code == 0 and result.is_file()
        write_json(out / 'execution.json', {'run': run, 'started_utc': started, 'finished_utc': utc_now(),
                    'execution_seconds': elapsed, 'return_code': code,
                    'status': 'query_completed' if completed else 'failed'})
        if not completed:
            raise RuntimeError(f'Run {run} failed; see {out / "stderr.log"} and stdout.log')
        metrics = evaluate(pd.read_csv(result), labels, evaluator, out)
        rows.append({'run': run, **metrics, 'execution_seconds': elapsed})
        frame = pd.DataFrame(rows)
        frame.to_csv(batch / 'metrics_per_run.csv', index=False)
        print(f'Run {run}: {elapsed:.2f} seconds', flush=True)
        print({k: round(v, 6) for k, v in metrics.items()}, flush=True)
    summary = pd.DataFrame({'metric': METRICS, 'mean': frame[METRICS].mean().values,
                            'std_dev_sample': frame[METRICS].std(ddof=1).values})
    summary.to_csv(batch / 'metrics_summary.csv', index=False)
    write_json(batch / 'execution_summary.json', {'completed_runs': len(rows),
               'total_execution_seconds': float(frame['execution_seconds'].sum()),
               'mean_execution_seconds': float(frame['execution_seconds'].mean())})
    print('\n=== Three-run mean and sample standard deviation ===', flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f'\nSaved results to: {batch}', flush=True)


if __name__ == '__main__':
    main()
