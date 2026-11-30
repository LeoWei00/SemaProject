import hashlib
import importlib.metadata
import importlib.util
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIGURE_DIR = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'sema_experiment/filter_map'
QUERY = ARCHIVE / 'queries/sema/q16.sql'
ALL_IDS = ARCHIVE / 'labels/all/q16_all.csv'
LABELS = ARCHIVE / 'labels/label/q16_label.csv'
EVALUATOR = ARCHIVE / 'results/calculate_metrics.py'
DATABASE = ROOT / 'data/duckdb/social_media.duckdb'
MODEL = 'openrouter/google/gemma-3-12b-it'
BASE_URL = 'http://127.0.0.1:4000/v1/'
EXPECTED_BUILD = '6f0dc7c'
MODEL_ARGS = {'context_window': 128000, 'max_output_tokens': 4096}
BATCH_SIZE = 1
CONTEXT_NAME = 'tweet text'
MODEL_SPEC = f"{{'model_name': 'gemma12b', 'batch_size': {BATCH_SIZE}}}"
NUM_RUNS = 1
FILTER_KEYS = {'filter_accuracy': 'accuracy', 'filter_precision': 'precision', 'filter_recall': 'recall', 'filter_f1': 'f1_score'}
MAP_KEYS = {'map_precision': 'precision', 'map_recall': 'recall', 'map_f1': 'f1_score', 'map_jaccard': 'jaccard_similarity', 'map_semantic_similarity': 'semantic_similarity'}
METRICS = list(FILTER_KEYS) + list(MAP_KEYS)


ELIGIBLE_SQL = """
SELECT t.TweetID AS TweetID, t.text AS text FROM twitter t JOIN user u
ON t.UserID = u.UserID WHERE u.Gender = 'Female'
AND t.TweetID IS NOT NULL AND t.Sentiment = 0.0 AND Klout > 50
"""
FILTER_PROMPT = 'Tweets with content as the tweet text are about job postings, recruitment announcements, hiring notices, or career opportunities related to AWS or cloud computing (has contents like hiring, job opening, career opportunity, we are looking for, join our team, etc.)'
MAP_PROMPT = ('From the job posting tweet text, extract the specific job titles and required skills mentioned.\n'
              'Return them as a comma-separated list (e.g., Software Engineer, Python, AWS, Machine Learning).\n'
              'Focus on concrete job titles and technical skills.')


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


FILTER_SQL = f"""
SELECT TweetID AS twitter_id, text, llm_filter(
    {MODEL_SPEC},
    {{'prompt': {sql_quote(FILTER_PROMPT)}}},
    {{'{CONTEXT_NAME}': text}}
) AS keep FROM eligible_tweets
"""
SELECT_SQL = """
SELECT twitter_id, text FROM filter_responses
WHERE lower(trim(CAST(keep AS VARCHAR))) = 'true'
"""
MAP_SQL = f"""
SELECT twitter_id, llm_complete(
    {MODEL_SPEC},
    {{'prompt': {sql_quote(MAP_PROMPT)}}},
    {{'{CONTEXT_NAME}': text}}
) AS info FROM selected_tweets
"""



def missing_count(series):
    return int((series.isna() | series.fillna('').astype(str).str.strip().str.lower().isin(['', 'null', 'none'])).sum())


def main():
    if duckdb.__version__ != '1.2.2':
        raise RuntimeError(f'Expected DuckDB 1.2.2, got {duckdb.__version__}')
    key = (os.environ.get('LITELLM_MASTER_KEY') or (Path.home() / '.sema_proxy_key').read_text(encoding='utf-8')).strip()
    if not key:
        raise RuntimeError('Missing local LiteLLM master key')
    for path in (DATABASE, QUERY, ALL_IDS, LABELS, EVALUATOR):
        if not path.is_file():
            raise FileNotFoundError(path)
    all_ids = pd.read_csv(ALL_IDS)
    labels = pd.read_csv(LABELS)
    evaluator = load_evaluator()
    with duckdb.connect(str(DATABASE), read_only=True) as source:
        tweets = source.execute(ELIGIBLE_SQL).fetchdf().astype(object)
    verify_ids(tweets, all_ids, labels)
    run_suffix = 'run' if NUM_RUNS == 1 else 'runs'
    batch = FIGURE_DIR / 'reproduction_results/flock' / datetime.now(timezone.utc).strftime(f'q16_{NUM_RUNS}{run_suffix}_%Y%m%dT%H%M%S_%fZ')
    batch.mkdir(parents=True, exist_ok=False)
    write_json(batch / 'configuration.json', {
        'model': MODEL,
        'temperature_source': 'legacy build default (not explicitly set)',
        'provider_routing': 'OpenRouter default (not pinned)',
        'runs': NUM_RUNS,
        'eligible_tweets': len(tweets),
        'reference_positive_tweets': len(labels),
        'proxy_model_alias': 'default',
        'proxy_url': BASE_URL,
        'extension': 'flockmtl',
        'expected_extension_build': EXPECTED_BUILD,
        'batch_size': BATCH_SIZE,
        'context_window': MODEL_ARGS['context_window'],
        'max_output_tokens': MODEL_ARGS['max_output_tokens'],
        'context_column_name': CONTEXT_NAME,
        'versions': {name: importlib.metadata.version(name) for name in ('duckdb', 'pandas', 'numpy', 'scikit-learn')},
        'labels_sha256': hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        'input_ids_sha256': hashlib.sha256(ALL_IDS.read_bytes()).hexdigest(),
        'evaluator_sha256': hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
        'original_query_sha256': hashlib.sha256(QUERY.read_bytes()).hexdigest(),
    })
    print(f'Results directory: {batch}', flush=True)
    print('Eligible tweets: 1030; reference-positive tweets: 133; IDs verified.', flush=True)
    rows = []
    for run in range(1, NUM_RUNS + 1):
        out = batch / str(run)
        out.mkdir()
        print(f'\n=== Run {run}/{NUM_RUNS} ===', flush=True)
        try:
            with duckdb.connect() as con:
                con.execute('LOAD flockmtl')
                build = con.execute("SELECT extension_version FROM duckdb_extensions() WHERE extension_name = 'flockmtl'").fetchone()[0]
                if build != EXPECTED_BUILD:
                    raise RuntimeError(f'Expected FlockMTL build {EXPECTED_BUILD}, got {build}')
                con.execute(f'CREATE SECRET (TYPE OPENAI, API_KEY {sql_quote(key)}, BASE_URL {sql_quote(BASE_URL)})')
                con.execute(f"CREATE MODEL('gemma12b', 'default', 'openai', {json.dumps(MODEL_ARGS)})")
                con.register('eligible_input', tweets)
                con.execute('CREATE TEMP TABLE eligible_tweets AS SELECT * FROM eligible_input')
                con.unregister('eligible_input')
                print('Stage 1: Semantic filter', flush=True)
                start = time.perf_counter()
                con.execute('CREATE TEMP TABLE filter_responses AS ' + FILTER_SQL)
                con.execute('CREATE TEMP TABLE selected_tweets AS ' + SELECT_SQL)
                filter_seconds = time.perf_counter() - start
                intermediate = con.execute('SELECT * FROM selected_tweets').fetchdf()
                intermediate.to_csv(out / 'q16_intermediate.csv', index=False)
                print(f'Stage 2: Extracting keywords from {len(intermediate)} tweets', flush=True)
                start = time.perf_counter()
                if len(intermediate):
                    predictions = con.execute(MAP_SQL).fetchdf()
                else:
                    predictions = pd.DataFrame(columns=['twitter_id', 'info'])
                map_seconds = time.perf_counter() - start
                elapsed = filter_seconds + map_seconds
            predictions.to_csv(out / 'q16_result.csv', index=False)
            if set(predictions['twitter_id']) != set(intermediate['twitter_id']):
                raise ValueError('Map output IDs differ from selected tweet IDs')
            metrics = evaluate(predictions, all_ids, labels, evaluator, out)
            write_json(out / 'execution.json', {'run': run, 'status': 'query_completed',
                        'filter_seconds': filter_seconds, 'map_seconds': map_seconds,
                        'execution_seconds': elapsed, 'missing_info': missing_count(predictions['info'])})
            rows.append({'run': run, **metrics, 'execution_seconds': elapsed})
            frame = pd.DataFrame(rows)
            frame.to_csv(batch / 'metrics_per_run.csv', index=False)
            print(f'Run {run}: {elapsed:.2f} seconds', flush=True)
            print({k: round(v, 6) for k, v in metrics.items()}, flush=True)
        except Exception:
            error = traceback.format_exc().replace(key, '[REDACTED]')
            (out / 'error.log').write_text(error, encoding='utf-8')
            raise RuntimeError(f'Run {run} failed; see {out / "error.log"}') from None
    summary = pd.DataFrame({'metric': METRICS, 'mean': frame[METRICS].mean().values,
                            'std_dev_sample': [None] * len(METRICS) if len(rows) == 1 else frame[METRICS].std(ddof=1).values})
    summary.to_csv(batch / 'metrics_summary.csv', index=False)
    write_json(batch / 'execution_summary.json', {'completed_runs': len(rows),
               'total_execution_seconds': float(frame['execution_seconds'].sum()),
               'mean_execution_seconds': float(frame['execution_seconds'].mean())})
    if len(rows) == 1:
        print('\n=== Single-run results ===', flush=True)
    else:
        print(f'\n=== {len(rows)}-run mean and sample standard deviation ===', flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f'\nSaved results to: {batch}', flush=True)


if __name__ == '__main__':
    main()
