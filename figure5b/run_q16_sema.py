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

ROOT = Path(__file__).resolve().parent.parent
FIGURE_DIR = Path(__file__).resolve().parent
SEMA = Path.home() / 'Sema'
EXECUTABLE = SEMA / 'build/release/duckdb'
ARCHIVE = ROOT / 'sema_experiment/filter_map'
QUERY = ARCHIVE / 'queries/sema/q16.sql'
ALL_IDS = ARCHIVE / 'labels/all/q16_all.csv'
LABELS = ARCHIVE / 'labels/label/q16_label.csv'
EVALUATOR = ARCHIVE / 'results/calculate_metrics.py'
DATABASE = ROOT / 'data/duckdb/social_media.duckdb'
MODEL = 'openrouter/google/gemma-3-12b-it'
URL = 'http://127.0.0.1:4000/v1/chat/completions'
NUM_RUNS = 3
FILTER_KEYS = {'filter_accuracy': 'accuracy', 'filter_precision': 'precision', 'filter_recall': 'recall', 'filter_f1': 'f1_score'}
MAP_KEYS = {'map_precision': 'precision', 'map_recall': 'recall', 'map_f1': 'f1_score', 'map_jaccard': 'jaccard_similarity', 'map_semantic_similarity': 'semantic_similarity'}
METRICS = list(FILTER_KEYS) + list(MAP_KEYS)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def sql_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def load_evaluator():
    spec = importlib.util.spec_from_file_location('sema_original_q16_metrics', EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_ids(tweets, all_ids, labels):
    for values, expected, name in [(tweets['TweetID'], 1030, 'input'), (all_ids['twitter_id'], 1030, 'all IDs'), (labels['twitter_id'], 133, 'positive labels')]:
        if len(values) != expected or not values.is_unique or values.isna().any():
            raise ValueError(f'Invalid {name}: expected {expected} unique non-null IDs, got {len(values)} rows')
    if set(tweets['TweetID']) != set(all_ids['twitter_id']):
        raise ValueError('Input IDs do not match archive')
    if not set(labels['twitter_id']) <= set(all_ids['twitter_id']):
        raise ValueError('Positive labels not contained in input IDs')


def evaluate(predictions, all_ids, labels, evaluator, out):
    eligible = set(all_ids['twitter_id'])
    reference = set(labels['twitter_id'])
    predicted = set(predictions['twitter_id'])
    if not predictions['twitter_id'].is_unique or predictions['twitter_id'].isna().any() or not predicted <= eligible:
        raise ValueError('Invalid predicted tweet IDs')
    binary = evaluator.calculate_binary_classification_metrics(all_ids['twitter_id'].tolist(), labels['twitter_id'].tolist(), predictions['twitter_id'].tolist())
    merged = pd.merge(predictions, labels, on='twitter_id', suffixes=('_pred', '_gt'))
    task = evaluator.calculate_keyword_extraction_metrics(merged['info_gt'].tolist(), merged['info_pred'].tolist())
    diagnostics = all_ids[['twitter_id']].copy()
    diagnostics['reference_selected'] = diagnostics['twitter_id'].isin(reference)
    diagnostics['predicted_selected'] = diagnostics['twitter_id'].isin(predicted)
    diagnostics = diagnostics.merge(labels.rename(columns={'info': 'info_gt'}), on='twitter_id', how='left')
    diagnostics = diagnostics.merge(predictions.rename(columns={'info': 'info_pred'}), on='twitter_id', how='left')
    diagnostics['map_evaluated'] = diagnostics['reference_selected'] & diagnostics['predicted_selected']
    diagnostics.to_csv(out / 'q16_evaluation_details.csv', index=False)
    return {**{k: float(binary[v]) for k, v in FILTER_KEYS.items()}, **{k: float(task[v]) for k, v in MAP_KEYS.items()}, 'selected_tweets': len(predicted), 'correctly_selected_tweets': len(merged), 'false_positives': len(predicted - reference), 'false_negatives': len(reference - predicted), 'missing_map_outputs': int(predictions['info'].isna().sum())}


def run_sql(sql, cwd, key):
    result = subprocess.run([str(EXECUTABLE), '-readonly', '-bail', str(DATABASE)], input=sql,
                            text=True, encoding='utf-8', errors='replace', cwd=cwd, capture_output=True)
    return result.returncode, result.stdout.replace(key, '[REDACTED]'), result.stderr.replace(key, '[REDACTED]')


def main():
    key = os.environ.get('LITELLM_MASTER_KEY')
    if not key:
        key = (Path.home() / '.sema_proxy_key').read_text(encoding='utf-8').strip()
    if not key:
        raise RuntimeError('Missing local LiteLLM master key')
    for path in (EXECUTABLE, QUERY, ALL_IDS, LABELS, EVALUATOR, DATABASE):
        if not path.is_file():
            raise FileNotFoundError(path)
    all_ids = pd.read_csv(ALL_IDS)
    labels = pd.read_csv(LABELS)
    evaluator = load_evaluator()
    query = QUERY.read_text(encoding='utf-8')
    settings = (f"SET llm_model = 'default';\nSET llm_url = {sql_quote(URL)};\n"
                f"SET llm_api_key = {sql_quote(key)};\n")
    batch = FIGURE_DIR / 'reproduction_results/sema' / datetime.now(timezone.utc).strftime('q16_3runs_%Y%m%dT%H%M%S_%fZ')
    batch.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(['git', '-C', str(SEMA), 'rev-parse', 'HEAD'], text=True).strip()
    version = subprocess.check_output([str(EXECUTABLE), '--version'], text=True).strip()
    write_json(batch / 'configuration.json', {
        'model': MODEL,
        'temperature': 0.0,
        'temperature_source': 'proxy configuration (reported)',
        'provider_routing': 'OpenRouter default (not pinned)',
        'runs': NUM_RUNS,
        'eligible_tweets': len(all_ids),
        'reference_positive_tweets': len(labels),
        'proxy_model_alias': 'default',
        'proxy_url': URL,
        'sema_commit': commit,
        'duckdb_version': version,
        'versions': {name: importlib.metadata.version(name) for name in ('litellm', 'pandas', 'numpy', 'scikit-learn')},
        'labels_sha256': hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        'input_ids_sha256': hashlib.sha256(ALL_IDS.read_bytes()).hexdigest(),
        'evaluator_sha256': hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
        'original_query_sha256': hashlib.sha256(QUERY.read_bytes()).hexdigest(),
    })
    print(f'Results directory: {batch}', flush=True)
    preflight = """COPY (SELECT t.TweetID AS TweetID FROM twitter t JOIN user u
        ON t.UserID = u.UserID WHERE u.Gender = 'Female' AND t.TweetID IS NOT NULL
        AND t.Sentiment = 0.0 AND Klout > 50)
        TO 'eligible_tweets.csv' WITH (FORMAT CSV, HEADER);"""
    code, stdout, stderr = run_sql(preflight, batch, key)
    preflight_file = batch / 'eligible_tweets.csv'
    log = batch / 'preflight.log'
    log.write_text(stdout + '\n' + stderr, encoding='utf-8')
    if code != 0 or not preflight_file.is_file():
        raise RuntimeError(f'Preflight failed; see {log}')
    try:
        verify_ids(pd.read_csv(preflight_file), all_ids, labels)
    except ValueError as exc:
        with log.open('a', encoding='utf-8') as f:
            f.write(f'\nID verification failed: {exc}\n')
        raise
    with log.open('a', encoding='utf-8') as f:
        f.write('\nEligible tweets: 1030; reference-positive tweets: 133; IDs verified.\n')
    print('Eligible tweets: 1030; reference-positive tweets: 133; IDs verified.', flush=True)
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
        result = out / 'q16_result.csv'
        completed = code == 0 and result.is_file()
        write_json(out / 'execution.json', {'run': run, 'started_utc': started, 'finished_utc': utc_now(),
                    'execution_seconds': elapsed, 'return_code': code,
                    'status': 'query_completed' if completed else 'failed'})
        if not completed:
            raise RuntimeError(f'Run {run} failed; see {out / "stderr.log"} and stdout.log')
        metrics = evaluate(pd.read_csv(result), all_ids, labels, evaluator, out)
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
