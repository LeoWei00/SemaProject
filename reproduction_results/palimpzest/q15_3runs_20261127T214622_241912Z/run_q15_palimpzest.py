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

ROOT = Path(__file__).resolve().parent
SEMA = Path.home() / 'Sema'
ARCHIVE = SEMA / 'sema_experiment/map_map'
DATABASE = ROOT / 'data/duckdb/movies_4.duckdb'
EXECUTABLE = SEMA / 'build/release/duckdb'
LABELS = ARCHIVE / 'labels/q15_label.csv'
EVALUATOR = ARCHIVE / 'results/calculate_metrics.py'
ORIGINAL_QUERY = ARCHIVE / 'queries/sema/q15.sql'
BASE_URL = 'http://127.0.0.1:4000/v1'
MODEL = 'openrouter/google/gemma-3-12b-it'
NUM_RUNS = 3
MAX_WORKERS = 8
METRICS = ['subset_accuracy', 'micro_f1', 'macro_f1', 'jaccard_micro', 'jaccard_macro']
ELIGIBLE_SQL = """
SELECT movie.movie_id, movie.overview FROM movie SEMI JOIN
    (SELECT pc.movie_id FROM production_country pc JOIN country c
    ON pc.country_id = c.country_id AND c.country_iso_code = 'US') pc
    ON movie.movie_id = pc.movie_id AND (movie.release_date BETWEEN '2000-01-01' AND '2015-12-31')
    AND movie.vote_average > 6.0 AND length(overview) < 255
"""
PROMPT1 = 'Extract all conflicts from the provided movie overview as one sentence.'
PROMPT2 = ('This is a multi-label classification task. Given the provided conflict, identify what the main character is in conflict with, '
           'and classify the it in the format "character vs X", where X is one or more of: '
           '[Character, Self, Society, Nature, Technology, Machine, Supernatural, Fate, Other].\n'
           'Output only X, as a comma-separated list (e.g., Self, Society).\n'
           'Do not include explanations or reasoning.')


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def verify_ids(frame, labels):
    for name, table in [('data', frame), ('reference', labels)]:
        if len(table) != 641 or not table['movie_id'].is_unique or table['movie_id'].isna().any():
            raise ValueError(f'{name}: expected 641 unique non-null movie IDs; got {len(table)} rows')
    if set(frame['movie_id']) != set(labels['movie_id']):
        raise ValueError('Movie IDs do not match reference labels')


def load_evaluator():
    spec = importlib.util.spec_from_file_location('original_metrics', EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(predictions, labels, evaluator, out):
    verify_ids(predictions, labels)
    merged = pd.merge(labels, predictions, on='movie_id', suffixes=('_true', '_pred'), validate='one_to_one')
    cats = evaluator.Q15_CATEGORIES
    true = [evaluator.parse_multilabel(x, cats) for x in merged['categories_true']]
    pred = [evaluator.parse_multilabel(x, cats) for x in merged['categories_pred']]
    valid = [i for i, (t, p) in enumerate(zip(true, pred)) if t and p]
    valid_set = set(valid)
    merged.iloc[[i for i in range(len(merged)) if i not in valid_set]].to_csv(out / 'excluded_records.csv', index=False)
    if not valid:
        raise ValueError('No valid classification pairs; inspect the saved predictions')
    scores = evaluator.calculate_multilabel_metrics([true[i] for i in valid], [pred[i] for i in valid], cats)
    return {**{name: float(scores[name]) for name in METRICS},
            'evaluated_movies': len(valid), 'excluded_movies': len(merged) - len(valid)}


def missing_count(series):
    return int((series.isna() | series.fillna('').astype(str).str.strip().str.lower().isin(['', 'null', 'none'])).sum())




def main():
    key = (Path.home() / '.sema_proxy_key').read_text(encoding='utf-8').strip()
    if not key:
        raise RuntimeError('Missing local proxy key')
    os.environ['VLLM_API_KEY'] = key
    import litellm
    import palimpzest as pz
    from pydantic import BaseModel, Field

    litellm.cache = None

    class ConflictResult(BaseModel):
        conflict: str = Field(description='All conflicts in the movie overview, expressed as one sentence.')

    class CategoryResult(BaseModel):
        categories: str = Field(description='Comma-separated conflict categories from Character, Self, Society, Nature, Technology, Machine, Supernatural, Fate, Other. No explanations.')

    for path in (DATABASE, EXECUTABLE, LABELS, EVALUATOR, ORIGINAL_QUERY):
        if not path.is_file():
            raise FileNotFoundError(path)
    labels = pd.read_csv(LABELS)
    evaluator = load_evaluator()
    raw = subprocess.check_output([str(EXECUTABLE), '-readonly', '-csv', '-header', str(DATABASE), '-c', ELIGIBLE_SQL], text=True, encoding='utf-8')
    eligible = pd.read_csv(io.StringIO(raw), keep_default_na=False)
    verify_ids(eligible, labels)
    if eligible['overview'].isna().any():
        raise ValueError('Unexpected null overview')
    records = [{'movie_id': int(row.movie_id), 'overview': str(row.overview)} for row in eligible.itertuples(index=False)]
    batch = ROOT / 'reproduction_results/palimpzest' / datetime.now(timezone.utc).strftime('q15_3runs_%Y%m%dT%H%M%S_%fZ')  # noqa: UP017
    batch.mkdir(parents=True, exist_ok=False)
    eligible.to_csv(batch / 'eligible_movies.csv', index=False)
    (batch / 'q15_original_sema.sql').write_bytes(ORIGINAL_QUERY.read_bytes())
    (batch / 'run_q15_palimpzest.py').write_bytes(Path(__file__).read_bytes())
    write_json(batch / 'configuration.json', {
        'model': MODEL, 'proxy_model_alias': 'default', 'proxy_base_url': BASE_URL,
        'temperature': 0.0, 'temperature_source': 'Palimpzest generator default; upstream request not independently audited',
        'provider_routing': 'OpenRouter default (not pinned)', 'runs': NUM_RUNS, 'expected_movies': 641,
        'policy': 'MaxQuality', 'execution_strategy': 'parallel', 'max_workers': MAX_WORKERS,
        'optimizer_strategy': 'pareto', 'client_response_cache': 'disabled', 'proxy_cache': 'not independently audited',
        'versions': {name: importlib.metadata.version(name) for name in ('palimpzest', 'pandas', 'numpy', 'scikit-learn', 'litellm')},
        'labels_sha256': hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        'evaluator_sha256': hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
        'original_query_sha256': hashlib.sha256(ORIGINAL_QUERY.read_bytes()).hexdigest(),
        'database': str(DATABASE), 'eligible_sql': ELIGIBLE_SQL,
        'map1_prompt': PROMPT1, 'map2_prompt': PROMPT2,
        'query_note': 'Reconstructed from original Sema SQL; original Palimpzest query and configuration unavailable. Two chained sem_map operators with typed output schemas and a projection between them.',
        'usage_note': 'Provider monetary cost not collected; local model alias may be priced at zero by Palimpzest.'})
    print(f'Results directory: {batch}', flush=True)
    print('Eligible movies: 641; reference IDs match.', flush=True)
    rows = []
    for run in range(1, NUM_RUNS + 1):
        out = batch / str(run)
        out.mkdir()
        print(f'\n=== Run {run}/{NUM_RUNS} ===', flush=True)
        previous = Path.cwd()
        try:
            os.chdir(out)
            model = pz.Model('openai/default', api_base=BASE_URL)
            dataset = pz.MemoryDataset(id=f'q15-{batch.name}-{run}', vals=[dict(record) for record in records])
            dataset = dataset.sem_map(ConflictResult, desc=PROMPT1, depends_on=['overview'])
            dataset = dataset.project(['movie_id', 'conflict'])
            dataset = dataset.sem_map(CategoryResult, desc=PROMPT2, depends_on=['conflict'])
            config = pz.QueryProcessorConfig(policy=pz.MaxQuality(), available_models=[model],
                execution_strategy='parallel', max_workers=MAX_WORKERS, optimizer_strategy='pareto', verbose=True)
            start = time.perf_counter()
            output = dataset.run(config)
            elapsed = time.perf_counter() - start
            frame = output.to_df()
            frame.to_csv(out / 'raw_output.csv', index=False)
            verify_ids(frame, labels)
            intermediate = frame[['movie_id', 'conflict']].copy()
            predictions = frame[['movie_id', 'categories']].copy()
            intermediate.to_csv(out / 'q15_intermediate.csv', index=False)
            predictions.to_csv(out / 'q15_result.csv', index=False)
            metrics = evaluate(predictions, labels, evaluator, out)
            write_json(out / 'metrics.json', metrics)
            write_json(out / 'execution.json', {'run': run, 'status': 'query_completed',
                'execution_seconds': elapsed, 'missing_conflicts': missing_count(intermediate.conflict),
                'missing_categories': missing_count(predictions.categories)})
            rows.append({'run': run, **metrics, 'execution_seconds': elapsed})
            pd.DataFrame(rows).to_csv(batch / 'metrics_per_run.csv', index=False)
            print(f'Run {run}: {elapsed:.2f} seconds', flush=True)
            print({k: round(v, 6) for k, v in metrics.items()}, flush=True)
        except Exception:  # noqa: BLE001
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
