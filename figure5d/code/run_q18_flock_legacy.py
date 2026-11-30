"""Figure 5(d): FlockMTL on the community build for DuckDB 1.2.2 (build 6f0dc7c, 3-argument API).

Same candidates, Sema prompt wording and model as run_q18_flock.py; only the FlockMTL build and its call syntax
differ. Run it with a Python environment that has duckdb==1.2.2, where INSTALL flockmtl FROM community gives 6f0dc7c:

  <venv with duckdb==1.2.2>/bin/python figure5d/code/run_q18_flock_legacy.py --runs 1 --batch-size 1

This build joins the base URL and 'chat/completions' without a slash, so the secret's BASE_URL gets a trailing '/'.
All FlockMTL builds share one storage file under ~/.duckdb, so run only one FlockMTL process at a time.
"""
import argparse
import json
import sys
import time
from datetime import UTC, datetime

import duckdb
import pandas as pd

import q18_common as common
from q18_common import (BASE_URL, DUCKDB_PATH, PROXY_MODEL, base_config, check_proxy, missing_count, proxy_key,
                        sample_ids, verify_candidates, versions, write_json, write_result)
from run_q18_flock import CANDIDATES, CONTEXT_NAME, PROMPTS, q

EXPECTED_BUILD = '6f0dc7c'
MODEL_ARGS = {'context_window': 128000, 'max_output_tokens': 4096}  # required keys in this build; it sends temperature 0.0


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', type=int, default=1)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--queries', nargs='+', default=list(common.QUERY_IDS), choices=common.QUERY_IDS)
    return p.parse_args()


def main():
    args = parse()
    check_proxy()
    key = proxy_key()
    with duckdb.connect() as c:
        c.execute(f"ATTACH {q(DUCKDB_PATH)} AS sm (READ_ONLY)")
        cands = {k: c.execute(CANDIDATES[k]).fetchdf().astype(object) for k in args.queries}
    for k in args.queries:
        verify_candidates(k, cands[k]['TweetID'], args.limit)
        if args.limit:
            keep = set(sample_ids(k, args.limit))
            cands[k] = cands[k][cands[k]['TweetID'].isin(keep)].reset_index(drop=True)

    tag = f'legacy-{EXPECTED_BUILD}-bs{args.batch_size}_' + (f'smoke{args.limit}' if args.limit else f'{args.runs}runs')
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%S_%fZ')
    batch = common.results_dir(args.limit) / 'flock' / f'q18_{tag}_{stamp}'
    batch.mkdir(parents=True)
    spec = f"{{'model_name': 'gemma12b', 'batch_size': {args.batch_size}}}"
    build = None
    rows = []
    for run in range(1, args.runs + 1):
        out = batch / str(run)
        out.mkdir()
        for k in args.queries:
            started = datetime.now(UTC).isoformat()
            with duckdb.connect() as con:
                con.execute('LOAD flockmtl')
                build = con.execute("SELECT extension_version FROM duckdb_extensions() "
                                    "WHERE extension_name = 'flockmtl'").fetchone()[0]
                if build != EXPECTED_BUILD:
                    sys.exit(f'Expected FlockMTL build {EXPECTED_BUILD}, got {build} (duckdb {duckdb.__version__})')
                con.execute(f"CREATE SECRET (TYPE OPENAI, API_KEY {q(key)}, BASE_URL {q(BASE_URL + '/')})")
                con.execute(f"CREATE MODEL('gemma12b', {q(PROXY_MODEL)}, 'openai', {json.dumps(MODEL_ARGS)})")
                con.register('cand_in', cands[k])
                con.execute('CREATE TEMP TABLE candidates AS SELECT * FROM cand_in')
                con.unregister('cand_in')
                t0 = time.perf_counter()
                con.execute(f"""CREATE TEMP TABLE decisions AS SELECT TweetID, text,
                    llm_filter({spec}, {{'prompt': {q(PROMPTS[k]['filter'])}}}, {{'{CONTEXT_NAME}': text}}) AS keep
                    FROM candidates""")
                con.execute("""CREATE TEMP TABLE kept AS SELECT TweetID, text FROM decisions
                    WHERE lower(trim(CAST(keep AS VARCHAR))) = 'true'""")
                t_filter = time.perf_counter() - t0
                con.execute('SELECT TweetID AS twitter_id, keep FROM decisions').fetchdf().to_csv(
                    out / f'{k}_filter_decisions.csv', index=False)
                res = con.execute(f"""SELECT TweetID AS twitter_id,
                    llm_complete({spec}, {{'prompt': {q(PROMPTS[k]['map'])}}}, {{'{CONTEXT_NAME}': text}}) AS type
                    FROM kept""").fetchdf()
                elapsed = time.perf_counter() - t0
            res = write_result(res, out / f'{k}_result.csv')
            write_json(out / f'{k}_execution.json', {
                'run': run, 'query': k, 'started_utc': started, 'filter_seconds': t_filter,
                'execution_seconds': elapsed, 'candidates': len(cands[k]), 'selected_tweets': len(res),
                'missing_types': missing_count(res['type'])})
            print(f'run {run} {k}: {len(res)} selected in {elapsed:.1f}s', flush=True)
            rows.append({'run': run, 'query': k, 'selected': len(res), 'execution_seconds': elapsed})
            pd.DataFrame(rows).to_csv(batch / 'execution_per_run.csv', index=False)

    write_json(batch / 'configuration.json', base_config(
        'flock', args, extension=f'flockmtl (community) build {build}', duckdb=duckdb.__version__,
        model_args=MODEL_ARGS, batch_size=args.batch_size, context_column_name=CONTEXT_NAME,
        flock_prompts={k: PROMPTS[k] for k in args.queries},
        variant_note='FlockMTL community build for DuckDB 1.2.2, 3-argument API.',
        versions=versions('duckdb', 'pandas', 'numpy')))
    print(f'Saved results to: {batch}', flush=True)


if __name__ == '__main__':
    main()
