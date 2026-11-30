import hashlib
import importlib.metadata
import importlib.util
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIGURE_DIR = Path(__file__).resolve().parent
ARCHIVE = Path.home() / 'Sema/sema_experiment/map_map'
DATABASE = ROOT / 'data/duckdb/movies_4.duckdb'
LABELS = ARCHIVE / 'labels/q15_label.csv'
EVALUATOR = ARCHIVE / 'results/calculate_metrics.py'
ORIGINAL_QUERY = ARCHIVE / 'queries/sema/q15.sql'
BASE_URL = 'http://127.0.0.1:4000/v1/'
MODEL = 'openrouter/google/gemma-3-12b-it'
EXPECTED_BUILD = '6f0dc7c'
MODEL_ARGS = {'context_window': 128000, 'max_output_tokens': 4096}
BATCH_SIZE = 1
MODEL_SPEC = f"{{'model_name': 'gemma12b', 'batch_size': {BATCH_SIZE}}}"
NUM_RUNS = 1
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


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


MAP1_SQL = f"""
SELECT movie_id, llm_complete(
    {MODEL_SPEC},
    {{'prompt': {quote(PROMPT1)}}},
    {{'movie overview': overview}}
) AS conflict FROM eligible_movies
"""
MAP2_SQL = f"""
SELECT movie_id, llm_complete(
    {MODEL_SPEC},
    {{'prompt': {quote(PROMPT2)}}},
    {{'conflict': conflict}}
) AS categories FROM conflicts
"""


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
    if duckdb.__version__ != '1.2.2':
        raise RuntimeError(f'Expected DuckDB 1.2.2, got {duckdb.__version__}')
    key = (Path.home() / '.sema_proxy_key').read_text(encoding='utf-8').strip()
    if not key:
        raise RuntimeError('Missing local proxy key')
    for path in (DATABASE, LABELS, EVALUATOR, ORIGINAL_QUERY):
        if not path.is_file():
            raise FileNotFoundError(path)
    labels = pd.read_csv(LABELS)
    evaluator = load_evaluator()
    with duckdb.connect(str(DATABASE), read_only=True) as source:
        eligible = source.execute(ELIGIBLE_SQL).fetchdf().astype(object)
    verify_ids(eligible, labels)
    run_suffix = 'run' if NUM_RUNS == 1 else 'runs'
    batch = FIGURE_DIR / 'reproduction_results/flock' / datetime.now(timezone.utc).strftime(f'q15_{NUM_RUNS}{run_suffix}_%Y%m%dT%H%M%S_%fZ')
    batch.mkdir(parents=True, exist_ok=False)
    write_json(batch / 'configuration.json', {
        'model': MODEL,
        'temperature_source': 'legacy build default (not explicitly set)',
        'provider_routing': 'OpenRouter default (not pinned)',
        'runs': NUM_RUNS,
        'eligible_movies': len(eligible),
        'proxy_model_alias': 'default',
        'proxy_url': BASE_URL,
        'extension': 'flockmtl',
        'expected_extension_build': EXPECTED_BUILD,
        'batch_size': BATCH_SIZE,
        'context_window': MODEL_ARGS['context_window'],
        'max_output_tokens': MODEL_ARGS['max_output_tokens'],
        'context_column_names': ['movie overview', 'conflict'],
        'versions': {name: importlib.metadata.version(name) for name in ('duckdb', 'pandas', 'numpy', 'scikit-learn')},
        'labels_sha256': hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        'evaluator_sha256': hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
        'original_query_sha256': hashlib.sha256(ORIGINAL_QUERY.read_bytes()).hexdigest(),
    })
    print(f'Results directory: {batch}', flush=True)
    print('Eligible movies: 641; reference IDs match.', flush=True)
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
                con.execute(f'CREATE SECRET (TYPE OPENAI, API_KEY {quote(key)}, BASE_URL {quote(BASE_URL)})')
                con.execute(f"CREATE MODEL('gemma12b', 'default', 'openai', {json.dumps(MODEL_ARGS)})")
                con.register('eligible_input', eligible)
                con.execute('CREATE TEMP TABLE eligible_movies AS SELECT * FROM eligible_input')
                con.unregister('eligible_input')
                start = time.perf_counter()
                print('Map 1: extract conflicts', flush=True)
                con.execute('CREATE TEMP TABLE conflicts AS ' + MAP1_SQL)
                first_elapsed = time.perf_counter() - start
                intermediate = con.execute('SELECT * FROM conflicts').fetchdf()
                intermediate.to_csv(out / 'q15_intermediate.csv', index=False)
                verify_ids(intermediate, labels)
                print(f'Map 1 complete: {first_elapsed:.2f}s; missing conflicts: {missing_count(intermediate.conflict)}', flush=True)
                second_start = time.perf_counter()
                print('Map 2: classify conflicts', flush=True)
                predictions = con.execute(MAP2_SQL).fetchdf()
                second_elapsed = time.perf_counter() - second_start
                elapsed = first_elapsed + second_elapsed
            predictions.to_csv(out / 'q15_result.csv', index=False)
            metrics = evaluate(predictions, labels, evaluator, out)
            write_json(out / 'execution.json', {'run': run, 'status': 'query_completed',
                        'map1_seconds': first_elapsed, 'map2_seconds': second_elapsed,
                        'execution_seconds': elapsed, 'missing_conflicts': missing_count(intermediate.conflict),
                        'missing_categories': missing_count(predictions.categories)})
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
