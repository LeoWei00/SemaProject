import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIGURE_DIR = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'sema_experiment/filter_map'
DATABASE = ROOT / 'data/duckdb/social_media.duckdb'
EXECUTABLE = Path.home() / 'Sema/build/release/duckdb'
ALL_IDS = ARCHIVE / 'labels/all/q16_all.csv'
LABELS = ARCHIVE / 'labels/label/q16_label.csv'
EVALUATOR = ARCHIVE / 'results/calculate_metrics.py'
ORIGINAL_QUERY = ARCHIVE / 'queries/sema/q16.sql'
BASE_URL = 'http://127.0.0.1:4000/v1'
MODEL = 'openrouter/google/gemma-3-12b-it'
NUM_RUNS = 3
MAX_WORKERS = 8
FILTER_KEYS = {'filter_accuracy': 'accuracy', 'filter_precision': 'precision', 'filter_recall': 'recall', 'filter_f1': 'f1_score'}
MAP_KEYS = {'map_precision': 'precision', 'map_recall': 'recall', 'map_f1': 'f1_score', 'map_jaccard': 'jaccard_similarity', 'map_semantic_similarity': 'semantic_similarity'}
METRICS = list(FILTER_KEYS) + list(MAP_KEYS)
ELIGIBLE_SQL = """
SELECT t.TweetID AS TweetID, t.text AS text FROM twitter t JOIN user u
ON t.UserID = u.UserID WHERE u.Gender = 'Female'
AND t.TweetID IS NOT NULL AND t.Sentiment = 0.0 AND Klout > 50
"""
FILTER_PROMPT = 'Tweets with the provided content are about job postings, recruitment announcements, hiring notices, or career opportunities related to AWS or cloud computing (has contents like hiring, job opening, career opportunity, we are looking for, join our team, etc.)'
MAP_PROMPT = ('From the provided job posting tweet, extract the specific job titles and required skills mentioned.\n'
              'Return them as a comma-separated list (e.g., Software Engineer, Python, AWS, Machine Learning).\n'
              'Focus on concrete job titles and technical skills.')


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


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


def missing_count(series):
    return int((series.isna() | series.fillna('').astype(str).str.strip().str.lower().isin(['', 'null', 'none'])).sum())


def main():
    key = (Path.home() / '.sema_proxy_key').read_text(encoding='utf-8').strip()
    if not key:
        raise RuntimeError('Missing local proxy key')
    os.environ['VLLM_API_KEY'] = key
    import palimpzest as pz
    import litellm
    from pydantic import BaseModel, Field

    litellm.cache = None

    class KeywordResult(BaseModel):
        info: str = Field(description='Comma-separated specific job titles and technical skills mentioned in the tweet.')

    for path in (DATABASE, EXECUTABLE, ALL_IDS, LABELS, EVALUATOR, ORIGINAL_QUERY):
        if not path.is_file():
            raise FileNotFoundError(path)
    all_ids = pd.read_csv(ALL_IDS)
    labels = pd.read_csv(LABELS)
    evaluator = load_evaluator()
    raw = subprocess.check_output([str(EXECUTABLE), '-readonly', '-csv', '-header', str(DATABASE), '-c', ELIGIBLE_SQL], text=True, encoding='utf-8')
    tweets = pd.read_csv(io.StringIO(raw), keep_default_na=False)
    verify_ids(tweets, all_ids, labels)
    records = [{'twitter_id': str(row.TweetID), 'text': str(row.text)} for row in tweets.itertuples(index=False)]
    batch = FIGURE_DIR / 'reproduction_results/palimpzest' / datetime.now(timezone.utc).strftime(f'q16_{NUM_RUNS}runs_%Y%m%dT%H%M%S_%fZ')
    batch.mkdir(parents=True, exist_ok=False)
    write_json(batch / 'configuration.json', {
        'model': MODEL,
        'temperature': 0.0,
        'temperature_source': 'generator default (expected)',
        'provider_routing': 'OpenRouter default (not pinned)',
        'runs': NUM_RUNS,
        'eligible_tweets': len(tweets),
        'reference_positive_tweets': len(labels),
        'proxy_model_alias': 'default',
        'proxy_url': BASE_URL,
        'policy': 'MinTime',
        'execution_strategy': 'parallel',
        'max_workers': MAX_WORKERS,
        'optimizer_strategy': 'pareto',
        'client_response_cache': 'disabled',
        'versions': {name: importlib.metadata.version(name) for name in ('palimpzest', 'pandas', 'numpy', 'scikit-learn', 'litellm')},
        'labels_sha256': hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        'input_ids_sha256': hashlib.sha256(ALL_IDS.read_bytes()).hexdigest(),
        'evaluator_sha256': hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
        'original_query_sha256': hashlib.sha256(ORIGINAL_QUERY.read_bytes()).hexdigest(),
    })
    print(f'Results directory: {batch}', flush=True)
    print(f'Eligible tweets: {len(tweets)}; reference-positive tweets: {len(labels)}; IDs verified.', flush=True)
    rows = []
    for run in range(1, NUM_RUNS + 1):
        out = batch / str(run)
        out.mkdir()
        print(f'\n=== Run {run}/{NUM_RUNS} ===', flush=True)
        previous = Path.cwd()
        try:
            os.chdir(out)
            model = pz.Model('openai/default', api_base=BASE_URL)
            dataset = pz.MemoryDataset(id=f'q16-{batch.name}-{run}', vals=[dict(record) for record in records])
            dataset = dataset.sem_filter(FILTER_PROMPT, depends_on=['text'])
            dataset = dataset.sem_map(KeywordResult, desc=MAP_PROMPT, depends_on=['text'])
            config = pz.QueryProcessorConfig(policy=pz.MinTime(), available_models=[model],
                execution_strategy='parallel', max_workers=MAX_WORKERS, optimizer_strategy='pareto', verbose=True)
            start = time.perf_counter()
            output = dataset.run(config)
            elapsed = time.perf_counter() - start
            frame = output.to_df()
            if frame.empty:
                frame = frame.reindex(columns=['twitter_id', 'text', 'info'])
            frame.to_csv(out / 'raw_output.csv', index=False)
            intermediate = frame[['twitter_id', 'text']].copy()
            predictions = frame[['twitter_id', 'info']].copy()
            intermediate.to_csv(out / 'q16_intermediate.csv', index=False)
            predictions.to_csv(out / 'q16_result.csv', index=False)
            metrics = evaluate(predictions, all_ids, labels, evaluator, out)
            write_json(out / 'execution.json', {'run': run, 'status': 'query_completed',
                'execution_seconds': elapsed, 'missing_info': missing_count(predictions['info'])})
            rows.append({'run': run, **metrics, 'execution_seconds': elapsed})
            pd.DataFrame(rows).to_csv(batch / 'metrics_per_run.csv', index=False)
            print(f'Run {run}: {elapsed:.2f} seconds', flush=True)
            print({k: round(v, 6) for k, v in metrics.items()}, flush=True)
        except Exception:
            (out / 'error.log').write_text(traceback.format_exc().replace(key, '[REDACTED]'), encoding='utf-8')
            raise RuntimeError(f'Run {run} failed; see {out / "error.log"}') from None
        finally:
            os.chdir(previous)
    frame = pd.DataFrame(rows)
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
