"""Shared setup for the Figure 5(e) Q19 reproduction scripts (run_q19_*.py).

Q19 (Authors dataset, BIRD): SemFilter + SemAgg.
  structured part : papers 2000-2011 in journals TODS/VLDB/TKDE/JDM/DKE with a keyword (789 candidates)
  SemFilter       : "is this paper related to database systems, data management, or query processing?"
  SemAgg          : one sentence summarising the research theme of all kept papers' keywords

Model: Gemma-3 12B (open source) served by Ollama on the local workstation (single RTX 5090),
called directly through Ollama's OpenAI-compatible API, temperature 0. The paper used Gemma-3 12B on vLLM.
The Sema binary runs in the `sema-v2` Docker container (its LLM client is Linux-only) and reaches Ollama
through docker/ollama_relay.py (host.docker.internal:11435 -> 192.168.1.213:11434).

Each run executes, per system, (1) the filter-only query  -> qXX_filter_result.csv (column id), and
(2) the full filter+aggregate query -> qXX_result.csv (column response), as in the authors' protocol
(sema_experiment/filter_aggregate/queries/*/q19_filter.*, q19.*).
Full runs go to figure5e/results/<system>/q19_<N>runs_<UTC>/<run>/; dry runs (--limit) go to figure5e/scratch/.
"""
import argparse
import hashlib
import importlib.metadata
import json
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

FIG_DIR = Path(__file__).resolve().parents[1]  # figure5e/
ROOT = FIG_DIR.parent  # project root: data/, Sema/, docker/
RESULTS = FIG_DIR / 'results'
METRICS = FIG_DIR / 'metrics'
FIGURES = FIG_DIR / 'figures'
SCRATCH = FIG_DIR / 'scratch'
ARCHIVE = ROOT / 'Sema' / 'sema_experiment' / 'filter_aggregate'  # fresh clone of BITQiKangK/Sema@duckdb-dev
LABELS_DIR = ARCHIVE / 'labels'
PARQUET_DIR = ROOT / 'data' / 'parquet' / 'authors'
DUCKDB_PATH = ROOT / 'data' / 'duckdb' / 'authors.duckdb'

OLLAMA_HOST = 'http://192.168.1.213:11434'
OLLAMA_V1 = OLLAMA_HOST + '/v1'
MODEL = 'gemma3:12b'
MODEL_NOTE = 'Gemma-3 12B (Ollama tag gemma3:12b) on local Ollama, OpenAI-compatible API, temperature 0'

# Docker side (Sema)
CONTAINER = 'sema-v2'
CONTAINER_ROOT = '/host'  # ROOT is bind-mounted here
SEMA_BIN = '/work/Sema/build/release/duckdb'
SEMA_LLM_URL = 'http://host.docker.internal:11435/v1/chat/completions'

QUERY_IDS = ('q19',)
EXPECTED_CANDIDATES = 789

# Prompts as written in the authors' original queries (sema_experiment/filter_aggregate/queries/).
SEMA_FILTER = ('Based on the keywords {p.Keyword}, determine if this paper is related to database systems, '
               'data management, or query processing')
SEMA_AGG = ('Summarize the main research theme reflected by the following keywords: {p.Keyword}.\n'
            'Respond with a concise, high-level scientific sentence')
# LOTUS original (queries/lotus/q19.py) - note the stray ')' at the end, kept verbatim.
LOTUS_FILTER = ('Based on the keywords {Keyword}, determine if this paper is related to database systems, '
                'data management, or query processing)')
LOTUS_AGG = ('Summarize the main research theme reflected by the following keywords: {Keyword}.\n '
             'Respond with a concise, high-level scientific sentence')


def parse_args(system, extra=None):
    p = argparse.ArgumentParser(description=f'Reproduce Figure 5(e) Q19 with {system}')
    p.add_argument('--runs', type=int, default=3, help='number of repeated runs (paper: 3)')
    p.add_argument('--limit', type=int, default=None,
                   help='dry run on N candidate papers (half reference-positive, half not)')
    if extra:
        extra(p)
    return p.parse_args()


def check_ollama():
    try:
        tags = json.loads(urllib.request.urlopen(OLLAMA_HOST + '/api/tags', timeout=10).read())
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f'Ollama is not reachable at {OLLAMA_HOST}') from exc
    names = {m['name'] for m in tags.get('models', [])}
    if MODEL not in names:
        raise RuntimeError(f'{MODEL} not available on Ollama ({sorted(names)})')
    return next(m for m in tags['models'] if m['name'] == MODEL)


def warm_up():
    """Load the model into GPU memory so the first timed query does not include model loading."""
    body = json.dumps({'model': MODEL, 'temperature': 0, 'max_tokens': 1,
                       'messages': [{'role': 'user', 'content': 'hi'}]}).encode()
    req = urllib.request.Request(OLLAMA_V1 + '/chat/completions', body, {'Content-Type': 'application/json'})
    urllib.request.urlopen(req, timeout=600).read()


def ollama_version():
    return json.loads(urllib.request.urlopen(OLLAMA_HOST + '/api/version', timeout=10).read())['version']


def all_ids():
    return pd.read_csv(LABELS_DIR / 'all_ids' / 'q19_all_ids.csv', dtype=str)['id'].str.strip().tolist()


def positive_ids():
    return pd.read_csv(LABELS_DIR / 'filtered_ids' / 'q19_filtered_ids.csv', dtype=str)['id'].str.strip().tolist()


def sample_ids(n):
    """Deterministic dry-run sample: n//2 reference positives, the rest reference negatives."""
    pos = sorted(positive_ids())
    neg = sorted(set(all_ids()) - set(pos))
    k = min(len(pos), max(1, n // 2))
    return pos[:k] + neg[:max(0, n - k)]


def load_candidates():
    """Structured part of the query in pandas, as in the original LOTUS script (Id, Keyword)."""
    paper = pd.read_parquet(PARQUET_DIR / 'Paper.parquet')
    journal = pd.read_parquet(PARQUET_DIR / 'Journal.parquet')
    journal = journal[journal['ShortName'].isin(['TODS', 'VLDB', 'TKDE', 'JDM', 'DKE'])]
    paper = paper[paper['Year'].between(2000, 2011)]
    paper = pd.merge(paper, journal, left_on='JournalId', right_on='Id', how='inner')
    paper = paper[paper['Keyword'].notnull()]
    return paper


def verify_candidates(ids, limit=None):
    got = {str(i).strip() for i in ids}
    if limit:
        return
    want = set(all_ids())
    if got != want or len(got) != EXPECTED_CANDIDATES:
        raise ValueError(f'q19: candidate IDs ({len(got)}) do not match q19_all_ids.csv ({len(want)})')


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


def new_batch(system, args):
    tag = f'smoke{args.limit}' if args.limit else f'{args.runs}runs'
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%S_%fZ')
    base = SCRATCH / 'results' if args.limit else RESULTS
    batch = base / system / f'q19_{tag}_{stamp}'
    batch.mkdir(parents=True, exist_ok=False)
    return batch


def base_config(system, args, **extra):
    model = check_ollama()
    return {
        'system': system, 'figure': 'Figure 5(e) Q19', 'runs': args.runs, 'dry_run_limit': args.limit,
        'model': MODEL, 'model_note': MODEL_NOTE, 'ollama_host': OLLAMA_HOST, 'ollama_version': ollama_version(),
        'ollama_model_digest': model.get('digest'), 'temperature': 0.0,
        'dataset': {'parquet_dir': str(PARQUET_DIR.relative_to(ROOT)), 'duckdb': str(DUCKDB_PATH.relative_to(ROOT)),
                    'paper_parquet_sha256': sha256(PARQUET_DIR / 'Paper.parquet')},
        'labels_sha256': {f: sha256(LABELS_DIR / f / f'q19_{f}.csv')
                          for f in ('all_ids', 'filtered_ids', 'label', 'all_keywords')},
        'started_utc': datetime.now(UTC).isoformat(),
        **extra,
    }


def write_filter_result(ids, path):
    out = pd.DataFrame({'id': [str(i).strip() for i in ids]})
    out.to_csv(path, index=False)
    return out


def write_agg_result(text, path):
    out = pd.DataFrame({'response': [text]})
    out.to_csv(path, index=False)
    return out
