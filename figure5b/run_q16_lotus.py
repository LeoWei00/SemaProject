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
DATA = ROOT / 'data' / 'parquet' / 'social_media'
ARCHIVE = ROOT / 'sema_experiment' / 'filter_map'
ALL_IDS = ARCHIVE / 'labels' / 'all' / 'q16_all.csv'
LABELS = ARCHIVE / 'labels' / 'label' / 'q16_label.csv'
EVALUATOR = ARCHIVE / 'results' / 'calculate_metrics.py'
ORIGINAL_QUERY = ARCHIVE / 'queries' / 'sema' / 'q16.sql'
MODEL = 'openrouter/google/gemma-3-12b-it'
NUM_RUNS = 3
FILTER = 'Tweets with content as {text} are about job postings, recruitment announcements, hiring notices, or career opportunities related to AWS or cloud computing (looking for phrases like hiring, job opening, career opportunity, we are looking for, join our team, etc.)'
MAP = 'From the job posting tweet {text}, extract the specific job titles and required skills mentioned.\nReturn them as a comma-separated list (e.g., Software Engineer, Python, AWS, Machine Learning).\nFocus on concrete job titles and technical skills'
FILTER_KEYS = {'filter_accuracy': 'accuracy', 'filter_precision': 'precision', 'filter_recall': 'recall', 'filter_f1': 'f1_score'}
MAP_KEYS = {'map_precision': 'precision', 'map_recall': 'recall', 'map_f1': 'f1_score', 'map_jaccard': 'jaccard_similarity', 'map_semantic_similarity': 'semantic_similarity'}
METRICS = list(FILTER_KEYS) + list(MAP_KEYS)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def load_evaluator():
    spec = importlib.util.spec_from_file_location('sema_original_q16_metrics', EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_data():
    tweets = pd.read_parquet(DATA / 'twitter.parquet')
    users = pd.read_parquet(DATA / 'user.parquet')
    users = users[users['Gender'] == 'Female']
    tweets = pd.merge(tweets, users, on='UserID', how='inner')
    tweets = tweets[tweets['Sentiment'] == 0.0]
    tweets = tweets[tweets['TweetID'].notnull()]
    tweets = tweets[tweets['Klout'] > 50]
    return tweets.copy()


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


def run_one(run_id, tweets, all_ids, labels, evaluator, lm, batch):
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
    selected = None
    try:
        print('Stage 1: Semantic filter', flush=True)
        filtered = tweets.copy().sem_filter(FILTER, default=False)
        selected = len(filtered)
        filtered.rename(columns={'TweetID': 'twitter_id'}).to_csv(
            out / 'q16_intermediate.csv', index=False)
        print(f'Stage 2: Extracting keywords from {selected} tweets', flush=True)
        if selected:
            mapped = filtered.sem_map(MAP)
            predictions = mapped[['TweetID', '_map']].rename(columns={'TweetID': 'twitter_id', '_map': 'info'})
        else:
            predictions = pd.DataFrame(columns=['twitter_id', 'info'])
        predictions.to_csv(out / 'q16_result.csv', index=False)
        status = 'query_completed'
    finally:
        elapsed = time.perf_counter() - start
        usage = usage_snapshot(lm)
        physical = usage['physical_usage']
        write_json(out / 'usage.json', {
            'run': run_id, 'status': status, 'started_utc': start_utc,
            'finished_utc': utc_now(), 'execution_seconds': elapsed,
            'model': MODEL, 'temperature': 0.0, 'lotus_cache_enabled': False,
            'planned_logical_requests': len(tweets) + selected if selected is not None else None, **usage})
        lm.print_total_usage()
        print(f'Run {run_id} execution time: {elapsed:.2f} seconds', flush=True)

    predictions = pd.read_csv(out / 'q16_result.csv')
    metrics = evaluate(predictions, all_ids, labels, evaluator, out)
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
    all_ids = pd.read_csv(ALL_IDS)
    labels = pd.read_csv(LABELS)
    tweets = load_data()
    verify_ids(tweets, all_ids, labels)
    print(f'Eligible tweets: {len(tweets)}; reference-positive tweets: {len(labels)}; IDs verified.')
    lm = LM(model=MODEL, temperature=0.0)
    lotus.settings.configure(lm=lm, enable_cache=False)

    lm.reset_stats()
    usage_snapshot(lm)

    batch = FIGURE_DIR / 'reproduction_results' / 'lotus' / datetime.now(timezone.utc).strftime('q16_3runs_%Y%m%dT%H%M%S_%fZ')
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
        'eligible_tweets': len(tweets),
        'reference_positive_tweets': len(labels),
        'lotus_cache_enabled': False,
        'versions': versions,
        'labels_sha256': hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        'input_ids_sha256': hashlib.sha256(ALL_IDS.read_bytes()).hexdigest(),
        'evaluator_sha256': hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
        'original_query_sha256': hashlib.sha256(ORIGINAL_QUERY.read_bytes()).hexdigest() if ORIGINAL_QUERY.is_file() else None,
    })
    print(f'New experiment directory: {batch}', flush=True)
    rows = []
    for run_id in range(1, NUM_RUNS + 1):
        rows.append(run_one(run_id, tweets, all_ids, labels, evaluator, lm, batch))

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
