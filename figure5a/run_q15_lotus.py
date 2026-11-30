import hashlib
import importlib.metadata
import importlib.util
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import lotus
import pandas as pd
from lotus.models import LM

ROOT = Path(__file__).resolve().parent.parent
FIGURE_DIR = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'parquet' / 'movies_4'
ARCHIVE = ROOT / 'sema_experiment' / 'map_map'
LABELS = ARCHIVE / 'labels' / 'q15_label.csv'
EVALUATOR = ARCHIVE / 'results' / 'calculate_metrics.py'
ORIGINAL_QUERY = ARCHIVE / 'queries' / 'sema' / 'q15.sql'
MODEL = 'openrouter/google/gemma-3-12b-it'
NUM_RUNS = 3
METRICS = ['subset_accuracy', 'micro_f1', 'macro_f1', 'jaccard_micro', 'jaccard_macro']

PROMPT1 = 'Extract all conflicts from movie {overview} as one sentence.'
PROMPT2 = ('This is a multi-label classification task. Given the conflicts {_map},'
           'identify what the main character is in conflict with, and classify the it in the format "character vs X", '
           'where X is one or more of: [Character, Self, Society, Nature, Technology, Machine, Supernatural, Fate, Other].\n'
           'Output only X, as a comma-separated list (e.g., Self, Society).\n'
           'Do not include explanations or reasoning.')


def utc_now():
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def load_evaluator():
    spec = importlib.util.spec_from_file_location('sema_original_metrics', EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_data():
    movies = pd.read_parquet(DATA / 'movie.parquet')
    production = pd.read_parquet(DATA / 'production_country.parquet')
    countries = pd.read_parquet(DATA / 'country.parquet')
    production = pd.merge(production, countries, on='country_id', how='inner')
    production = production[production['country_iso_code'] == 'US']
    movies = movies[movies['movie_id'].isin(production['movie_id'])]
    movies = movies[movies['vote_average'] > 6.0]
    movies = movies[movies['release_date'].between('2000-01-01', '2015-12-31')]
    movies = movies[movies['overview'].str.len() < 255]
    return movies.copy()


def verify_ids(df, labels):
    if len(df) != 641 or len(labels) != 641:
        raise ValueError(f'Expected 641 records in both files; got {len(df)}, {len(labels)}')
    if not df['movie_id'].is_unique or not labels['movie_id'].is_unique:
        raise ValueError('Duplicate movie IDs')
    if set(df['movie_id']) != set(labels['movie_id']):
        raise ValueError('Movie IDs do not match reference labels')


def evaluate(predictions, labels, evaluator, out_dir):
    verify_ids(predictions, labels)
    merged = pd.merge(labels, predictions, on='movie_id', how='inner',
                      suffixes=('_true', '_pred'))
    cats = evaluator.Q15_CATEGORIES
    y_true = [evaluator.parse_multilabel(x, cats) for x in merged['categories_true']]
    y_pred = [evaluator.parse_multilabel(x, cats) for x in merged['categories_pred']]

    valid = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) if len(t) > 0 and len(p) > 0]
    if not valid:
        raise ValueError('No valid classification pairs for evaluation')
    valid_set = set(valid)
    merged.iloc[[i for i in range(len(merged)) if i not in valid_set]].to_csv(
        out_dir / 'excluded_records.csv', index=False)
    scores = evaluator.calculate_multilabel_metrics(
        [y_true[i] for i in valid], [y_pred[i] for i in valid], cats)
    return {**{name: float(scores[name]) for name in METRICS},
            'evaluated_movies': len(valid), 'excluded_movies': len(merged) - len(valid)}


def usage_snapshot(lm):
    stats = lm.stats
    physical = stats.physical_usage
    virtual = stats.virtual_usage
    def serialize(usage):
        fields = ('prompt_tokens', 'completion_tokens', 'total_tokens', 'total_cost',
                  'cached_prompt_tokens', 'cache_creation_tokens')
        return {f: (float(getattr(usage, f)) if f == 'total_cost' else int(getattr(usage, f)))
                for f in fields if getattr(usage, f, None) is not None}
    return {'physical_usage': serialize(physical), 'virtual_usage': serialize(virtual),
            'cache_hits': getattr(stats, 'cache_hits', None),
            'operator_cache_hits': getattr(stats, 'operator_cache_hits', None)}


def run_one(run_id, movies, labels, evaluator, lm, batch):
    out = batch / str(run_id)
    out.mkdir()
    lm.reset_stats()
    before = usage_snapshot(lm)
    if any(before['physical_usage'].get(key, 0) != 0 for key in
           ('prompt_tokens', 'completion_tokens', 'total_tokens', 'total_cost')):
        raise RuntimeError('LOTUS usage counters did not reset')
    print(f'\n=== Run {run_id}/{NUM_RUNS} ===', flush=True)
    start_utc = utc_now()
    start = time.perf_counter()
    status = 'incomplete'
    try:
        print('Stage 1: Extracting conflicts', flush=True)
        mapped = movies.copy().sem_map(PROMPT1)
        mapped.to_csv(out / 'q15_intermediate.csv', index=False)
        print('Stage 2: Classifying conflicts', flush=True)
        classified = mapped.sem_map(PROMPT2, suffix='_categories')
        predictions = classified[['movie_id', '_categories']].rename(columns={'_categories': 'categories'})
        predictions.to_csv(out / 'q15_result.csv', index=False)
        status = 'query_completed'
    finally:
        elapsed = time.perf_counter() - start
        usage = usage_snapshot(lm)
        physical = usage['physical_usage']
        write_json(out / 'usage.json', {
            'run': run_id, 'status': status, 'started_utc': start_utc,
            'finished_utc': utc_now(), 'execution_seconds': elapsed,
            'model': MODEL, 'temperature': 0.0, 'lotus_cache_enabled': False,
            'planned_logical_requests': 2 * len(movies), **usage})
        lm.print_total_usage()
        print(f'Run {run_id} execution time: {elapsed:.2f} seconds', flush=True)

    predictions = pd.read_csv(out / 'q15_result.csv')
    metrics = evaluate(predictions, labels, evaluator, out)
    print('Metrics:', {k: round(v, 6) for k, v in metrics.items()})
    return {'run': run_id, **metrics, 'execution_seconds': elapsed,
            'prompt_tokens': physical.get('prompt_tokens'),
            'completion_tokens': physical.get('completion_tokens'),
            'total_tokens': physical.get('total_tokens'),
            'lotus_reported_cost_usd': physical.get('total_cost'),
            'cache_hits': usage['cache_hits'], 'operator_cache_hits': usage['operator_cache_hits']}


def main():
    if not os.environ.get('OPENROUTER_API_KEY'):
        raise RuntimeError('Set OPENROUTER_API_KEY in the current PowerShell session first.')
    evaluator = load_evaluator()
    labels = pd.read_csv(LABELS)
    movies = load_data()
    verify_ids(movies, labels)
    print(f'Eligible movies: {len(movies)}; reference IDs match.')
    lm = LM(model=MODEL, temperature=0.0)
    lotus.settings.configure(lm=lm, enable_cache=False)

    lm.reset_stats()
    usage_snapshot(lm)

    batch = FIGURE_DIR / 'reproduction_results' / 'lotus' / datetime.now(timezone.utc).strftime('q15_3runs_%Y%m%dT%H%M%S_%fZ')  # noqa: UP017
    batch.mkdir(parents=True, exist_ok=False)
    versions = {}
    for name in ['lotus-ai', 'litellm', 'pandas', 'numpy', 'pyarrow', 'scikit-learn']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    write_json(batch / 'configuration.json', {
        'model': MODEL,
        'temperature': 0.0,
        'temperature_source': 'explicit',
        'provider_routing': 'OpenRouter default (not pinned)',
        'runs': NUM_RUNS,
        'eligible_movies': len(movies),
        'lotus_cache_enabled': False,
        'versions': versions,
        'labels_sha256': hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        'evaluator_sha256': hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
        'original_query_sha256': hashlib.sha256(ORIGINAL_QUERY.read_bytes()).hexdigest() if ORIGINAL_QUERY.is_file() else None,
    })
    print(f'New experiment directory: {batch}', flush=True)
    rows = []
    for run_id in range(1, NUM_RUNS + 1):
        rows.append(run_one(run_id, movies, labels, evaluator, lm, batch))

        pd.DataFrame(rows).to_csv(batch / 'metrics_per_run.csv', index=False)
    frame = pd.DataFrame(rows)
    summary = pd.DataFrame({'metric': METRICS,
                            'mean': frame[METRICS].mean().values,
                            'std_dev_sample': frame[METRICS].std(ddof=1).values})
    summary.to_csv(batch / 'metrics_summary.csv', index=False)
    fields = ['execution_seconds', 'prompt_tokens', 'completion_tokens', 'total_tokens', 'lotus_reported_cost_usd']
    totals = {key: (float(frame[key].sum()) if frame[key].notna().all() else None) for key in fields}
    write_json(batch / 'usage_summary.json', {'completed_runs': len(rows), 'totals': totals,
             'note': 'LOTUS-reported usage/cost; actual billed cost may differ. Logical requests are not actual HTTP request counts.'})
    print('\n=== Three-run mean and sample standard deviation ===')
    print(summary.to_string(index=False))
    print('\nTotal usage (LOTUS-reported):', totals)
    print('Saved results to:', batch)


if __name__ == '__main__':
    main()
