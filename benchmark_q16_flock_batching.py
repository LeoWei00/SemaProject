import argparse
import importlib.util
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'sema_experiment/filter_map'
DATABASE = ROOT / 'data/duckdb/social_media.duckdb'
BASE_URL = 'http://127.0.0.1:4000/v1'
FILTER_PROMPT = 'Tweets with the provided content are about job postings, recruitment announcements, hiring notices, or career opportunities related to AWS or cloud computing (has contents like hiring, job opening, career opportunity, we are looking for, join our team, etc.)'
MAP_PROMPT = ('From the provided job posting tweet, extract the specific job titles and required skills mentioned.\n'
              'Return them as a comma-separated list (e.g., Software Engineer, Python, AWS, Machine Learning).\n'
              'Focus on concrete job titles and technical skills.')
ELIGIBLE_SQL = """
SELECT t.TweetID AS TweetID, t.text AS text FROM twitter t JOIN user u
ON t.UserID = u.UserID WHERE u.Gender = 'Female'
AND t.TweetID IS NOT NULL AND t.Sentiment = 0.0 AND Klout > 50
"""


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def verify_ids(actual, expected):
    if actual.isna().any() or not actual.is_unique or set(actual) != set(expected):
        raise ValueError('Output IDs do not match the input IDs')


def load_evaluator():
    spec = importlib.util.spec_from_file_location('original_metrics', ARCHIVE / 'results/calculate_metrics.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_operator(inputs, batch_size, key, operator, prompt, output_name):
    args = {'batch_size': batch_size, 'model_parameters': {'temperature': 0.0}}
    with duckdb.connect() as con:
        con.execute('LOAD flockmtl')
        con.execute(f'CREATE SECRET (TYPE OPENAI, API_KEY {quote(key)}, BASE_URL {quote(BASE_URL)})')
        con.execute(f"CREATE MODEL('gemma12b', 'default', 'openai', {json.dumps(args)})")
        con.register('input_frame', inputs[['TweetID', 'text']])
        con.execute('CREATE TEMP TABLE benchmark_input AS SELECT * FROM input_frame')
        con.unregister('input_frame')
        start = time.perf_counter()
        result = con.execute(f"""
SELECT TweetID AS twitter_id, {operator}(
    {{'model_name': 'gemma12b'}},
    {{'prompt': {quote(prompt)}, 'context_columns': [{{'data': text}}]}}
) AS {output_name} FROM benchmark_input
""").fetchdf()
        elapsed = time.perf_counter() - start
    verify_ids(result['twitter_id'], inputs['TweetID'])
    return result, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-sizes', nargs='+', type=int, default=[2, 4, 8, 16])
    options = parser.parse_args()
    if any(n < 1 for n in options.batch_sizes) or len(set(options.batch_sizes)) != len(options.batch_sizes):
        parser.error('Batch sizes must be distinct positive integers')
    key = (Path.home() / '.sema_proxy_key').read_text(encoding='utf-8').strip()
    if not key:
        raise RuntimeError('Missing proxy key')
    evaluator = load_evaluator()
    labels = pd.read_csv(ARCHIVE / 'labels/label/q16_label.csv')
    all_ids = pd.read_csv(ARCHIVE / 'labels/all/q16_all.csv')['twitter_id']
    with duckdb.connect(str(DATABASE), read_only=True) as source:
        tweets = source.execute(ELIGIBLE_SQL).fetchdf()
    for ids, n in [(tweets['TweetID'], 1030), (all_ids, 1030), (labels['twitter_id'], 133)]:
        if len(ids) != n or not ids.is_unique or ids.isna().any():
            raise ValueError('Unexpected input or reference IDs')
    verify_ids(tweets['TweetID'], all_ids)
    if not set(labels['twitter_id']) <= set(all_ids):
        raise ValueError('Reference IDs do not match')
    tweets['reference_selected'] = tweets['TweetID'].isin(labels['twitter_id'])
    sample = pd.concat([
        tweets[tweets['reference_selected']].sample(n=16, random_state=2025),
        tweets[~tweets['reference_selected']].sample(n=16, random_state=2025)
    ]).sample(frac=1, random_state=2025).reset_index(drop=True)
    map_sample = sample[sample['reference_selected']].reset_index(drop=True)
    out = ROOT / 'reproduction_results/flock' / datetime.now(timezone.utc).strftime('q16_batch_benchmark_%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True, exist_ok=False)
    sample.to_csv(out / 'sample.csv', index=False)
    (out / 'configuration.json').write_text(json.dumps({
        'batch_sizes': options.batch_sizes, 'filter_sample_size': 32, 'map_sample_size': 16,
        'seed': 2025, 'model': 'openrouter/google/gemma-3-12b-it', 'temperature': 0.0,
        'filter_prompt': FILTER_PROMPT, 'map_prompt': MAP_PROMPT,
        'map_note': 'Fixed reference-positive tweets, independent of filter predictions.',
        'timing_note': 'Elapsed query plus result fetch; connection setup and evaluation excluded.'
    }, indent=2), encoding='utf-8')
    print(f'Results directory: {out}', flush=True)
    print('Filter: 32 tweets (16 positive, 16 negative). Map: same 16 positive tweets per setting.', flush=True)
    rows = []
    for n in options.batch_sizes:
        print(f'\n=== batch_size={n} ===', flush=True)
        row = {'batch_size': n, 'filter_n': 32, 'map_n': 16}
        rows.append(row)
        try:
            print('Filtering...', flush=True)
            result, elapsed = run_operator(sample, n, key, 'llm_filter', FILTER_PROMPT, 'filter_response')
            row['filter_seconds'] = elapsed
            result = result.merge(sample[['TweetID', 'reference_selected']], left_on='twitter_id', right_on='TweetID', validate='one_to_one').drop(columns='TweetID')
            norm = result['filter_response'].astype('string').str.strip().str.lower()
            selected = norm.eq('true').fillna(False)
            negative = norm.eq('false').fillna(False)
            invalid = ~(selected | negative)
            reference = result['reference_selected']
            row.update({'filter_true': int(selected.sum()), 'filter_false': int(negative.sum()),
                        'filter_invalid': int(invalid.sum()), 'filter_sql_null': int(norm.isna().sum()),
                        'tp': int((reference & selected).sum()), 'fp': int((~reference & selected).sum()),
                        'fn': int((reference & ~selected).sum()), 'tn': int((~reference & ~selected).sum())})
            scores = evaluator.calculate_binary_classification_metrics(result['twitter_id'].tolist(), result.loc[reference, 'twitter_id'].tolist(), result.loc[selected, 'twitter_id'].tolist())
            row.update({f'filter_{k}': float(scores[v]) for k, v in {'accuracy':'accuracy', 'precision':'precision', 'recall':'recall', 'f1':'f1_score'}.items()})
            row['filter_status'] = 'ok' if not invalid.any() else 'invalid_responses'
            result['normalized_response'] = norm
            result.to_csv(out / f'batch_{n}_filter.csv', index=False)
            print(f'Filter: {elapsed:.2f}s; true={row["filter_true"]}, false={row["filter_false"]}, invalid={row["filter_invalid"]}; F1={row["filter_f1"]:.4f}', flush=True)
        except Exception as error:
            row['filter_status'] = 'failed'
            row['filter_error'] = str(error).replace(key, '[REDACTED]')
            print(f'Filter failed: {row["filter_error"]}', flush=True)
        pd.DataFrame(rows).to_csv(out / 'benchmark_summary.csv', index=False)
        try:
            print('Extracting keywords...', flush=True)
            result, elapsed = run_operator(map_sample, n, key, 'llm_complete', MAP_PROMPT, 'info')
            row['map_seconds'] = elapsed
            result = result.merge(labels[['twitter_id', 'info']].rename(columns={'info': 'info_gt'}), on='twitter_id', validate='one_to_one')
            normalized = result['info'].astype('string').str.strip().str.lower()
            missing = normalized.isna() | normalized.isin(['', 'null', 'none'])
            row['map_missing'] = int(missing.sum())
            row['map_unique_nonempty'] = int(normalized[~missing].nunique())
            row['map_max_identical_nonempty'] = int(normalized[~missing].value_counts().max()) if (~missing).any() else 0
            scores = evaluator.calculate_keyword_extraction_metrics(result['info_gt'].tolist(), result['info'].mask(missing).tolist())
            row.update({f'map_{k}': float(scores[v]) for k, v in {'precision':'precision', 'recall':'recall', 'f1':'f1_score', 'jaccard':'jaccard_similarity', 'semantic_similarity':'semantic_similarity'}.items()})
            row['map_status'] = 'ok' if not missing.any() else 'missing_outputs'
            result.to_csv(out / f'batch_{n}_map.csv', index=False)
            print(f'Map: {elapsed:.2f}s; missing={row["map_missing"]}, unique={row["map_unique_nonempty"]}; F1={row["map_f1"]:.4f}', flush=True)
        except Exception as error:
            row['map_status'] = 'failed'
            row['map_error'] = str(error).replace(key, '[REDACTED]')
            print(f'Map failed: {row["map_error"]}', flush=True)
        if 'filter_seconds' in row and 'map_seconds' in row:
            row['total_seconds'] = row['filter_seconds'] + row['map_seconds']
        pd.DataFrame(rows).to_csv(out / 'benchmark_summary.csv', index=False)
    frame = pd.DataFrame(rows)
    columns = ['batch_size', 'filter_status', 'map_status', 'filter_seconds', 'map_seconds', 'total_seconds', 'filter_f1', 'map_f1', 'filter_invalid', 'map_missing', 'map_unique_nonempty']
    print('\n=== Benchmark summary ===', flush=True)
    print(frame.reindex(columns=columns).to_string(index=False), flush=True)
    print(f'Full results: {out / "benchmark_summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
