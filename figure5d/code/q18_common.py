"""Shared setup for the Figure 5(d) Q18 reproduction scripts (run_q18_*.py).

All four systems reach the model through the local LiteLLM proxy (alias "default"
-> openrouter/google/gemma-3-12b-it, provider pinned to DeepInfra, temperature 0).
Full runs go to figure5d/results/<system>/q18_<tag>_<UTC>/<run>/qXX_result.csv (columns twitter_id,type);
dry runs (--limit) go to figure5d/scratch/results/, which is not committed.
The authors' results under sema_experiment/ are left alone.
"""
import argparse
import hashlib
import importlib.metadata
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

FIG_DIR = Path(__file__).resolve().parents[1]  # figure5d/
ROOT = FIG_DIR.parent  # project root: data/, sema_experiment/
RESULTS = FIG_DIR / 'results'
METRICS = FIG_DIR / 'metrics'
FIGURES = FIG_DIR / 'figures'
SCRATCH = FIG_DIR / 'scratch'
ARCHIVE = ROOT / 'sema_experiment' / 'filter_map'
LABELS_DIR = ARCHIVE / 'labels'
DUCKDB_PATH = ROOT / 'data' / 'duckdb' / 'social_media.duckdb'
PARQUET_DIR = ROOT / 'data' / 'bird_datasets_parquet' / 'social_media'
SEMA_DIR = Path.home() / 'Sema'
SEMA_BIN = SEMA_DIR / 'build' / 'release' / 'duckdb'
PROXY_KEY_FILE = Path.home() / '.sema_proxy_key'
LITELLM_CONFIG = Path.home() / 'litellm_config.yaml'
BASE_URL = 'http://127.0.0.1:4000/v1'
PROXY_MODEL = 'default'
MODEL = 'openrouter/google/gemma-3-12b-it'
PROVIDER = 'DeepInfra (pinned in LiteLLM config, allow_fallbacks=false)'
QUERY_IDS = ('q18',)

# Prompts copied verbatim from queries/sema/q18.sql. Placeholder {text} = tweet text.
QUERIES = {
    'q18': {
        'expected_candidates': 1142,
        'filter': ('Tweet with content as {text} mentions amazon web services or cloud services, including specific '
                   'AWS products or general cloud computing issues'),
        'map': ('From this tweet "{text}", extract the main topic or subject being discussed about programming or '
                'development.\nReturn the matching category in one of the following categories: [performance '
                'optimization, learning resources, job opportunities, technical issues, new features, other].\n'
                'Output only the category that best fits the tweet, without any other text or reasoning.'),
    },
}


def parse_args(system):
    p = argparse.ArgumentParser(description=f'Reproduce Figure 5(d) Q18 with {system}')
    p.add_argument('--runs', type=int, default=3, help='number of repeated runs (paper: 3)')
    p.add_argument('--limit', type=int, default=None,
                   help='dry run on N candidate tweets per query (half labelled, half not)')
    p.add_argument('--queries', nargs='+', default=list(QUERY_IDS), choices=QUERY_IDS)
    return p.parse_args()


def proxy_key():
    key = PROXY_KEY_FILE.read_text(encoding='utf-8').strip()
    if not key:
        raise RuntimeError(f'Empty proxy key in {PROXY_KEY_FILE}')
    return key


def check_proxy():
    import urllib.request
    try:
        urllib.request.urlopen(BASE_URL.rsplit('/v1', 1)[0] + '/health/liveliness', timeout=5).read()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError('LiteLLM proxy is not reachable on 127.0.0.1:4000; start it before running') from exc


def all_ids(q):
    return pd.read_csv(LABELS_DIR / 'all' / f'{q}_all.csv', dtype=str)['twitter_id'].str.strip().tolist()


def label_ids(q):
    return pd.read_csv(LABELS_DIR / 'label' / f'{q}_label.csv', dtype=str).iloc[:, 0].str.strip().tolist()


def sample_ids(q, n):
    """Deterministic dry-run sample: up to n//2 labelled positives, the rest unlabelled candidates."""
    pos = sorted(label_ids(q))
    neg = sorted(set(all_ids(q)) - set(pos))
    k = min(len(pos), max(1, n // 2))
    return pos[:k] + neg[:max(0, n - k)]


def load_candidates(q):
    """Structured part of the query in pandas (as in the original LOTUS scripts): TweetID, text."""
    tw = pd.read_parquet(PARQUET_DIR / 'twitter.parquet')
    loc = pd.read_parquet(PARQUET_DIR / 'location.parquet')
    loc = loc[loc['Country'].isin(['United States', 'Canada', 'United Kingdom'])]
    tw = tw[(tw['Sentiment'] >= 3.0) & (tw['Reach'] > 1000)]
    tw = pd.merge(tw, loc[['LocationID']], on='LocationID', how='inner')
    tw = tw[tw['TweetID'].notnull()]
    return tw[['TweetID', 'text']].astype(object).reset_index(drop=True)


def verify_candidates(q, ids, limit=None):
    got = {str(i).strip() for i in ids}
    if limit:
        return
    want = set(all_ids(q))
    if got != want or len(got) != QUERIES[q]['expected_candidates']:
        raise ValueError(f'{q}: candidate IDs ({len(got)}) do not match {q}_all.csv ({len(want)})')


def restrict(df, q, limit, id_col='TweetID'):
    if not limit:
        return df
    keep = set(sample_ids(q, limit))
    return df[df[id_col].isin(keep)].reset_index(drop=True)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding='utf-8')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def versions(*names):
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out


def results_dir(limit):
    """Full runs are kept in results/; dry runs go to scratch/."""
    return SCRATCH / 'results' if limit else RESULTS


def new_batch(system, args):
    tag = f'smoke{args.limit}' if args.limit else f'{args.runs}runs'
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%S_%fZ')
    batch = results_dir(args.limit) / system / f'q18_{tag}_{stamp}'
    batch.mkdir(parents=True, exist_ok=False)
    return batch


def base_config(system, args, **extra):
    return {
        'system': system, 'figure': 'Figure 5(d) Q18', 'queries': args.queries,
        'runs': args.runs, 'dry_run_limit': args.limit,
        'model': MODEL, 'proxy_model_alias': PROXY_MODEL, 'proxy_base_url': BASE_URL, 'provider': PROVIDER,
        'temperature': 0.0, 'litellm_config_sha256': sha256(LITELLM_CONFIG),
        'labels_sha256': {q: {'all': sha256(LABELS_DIR / 'all' / f'{q}_all.csv'),
                              'label': sha256(LABELS_DIR / 'label' / f'{q}_label.csv')} for q in args.queries},
        'prompts': {q: QUERIES[q] for q in args.queries},
        'started_utc': datetime.now(UTC).isoformat(),
        **extra,
    }


def write_result(df, path):
    """Normalise to twitter_id,type (first column = id, second = predicted category)."""
    out = df.iloc[:, :2].copy()
    out.columns = ['twitter_id', 'type']
    out['twitter_id'] = out['twitter_id'].astype(str).str.strip()
    out.to_csv(path, index=False)
    return out


def missing_count(series):
    s = series.fillna('').astype(str).str.strip().str.lower()
    return int(s.isin(['', 'null', 'none', 'nan']).sum())
