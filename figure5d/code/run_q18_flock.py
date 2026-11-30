"""Figure 5(d): FlockMTL rewrite of the Sema Q18 query (no original FlockMTL query exists).

llm_filter for the semantic predicate, llm_complete for the projection; tweet text goes in
context_columns, so "{text}" is dropped from the prompts. Candidates are materialised first
so the LLM only sees tweets that pass the structured predicates.

  flock_env/bin/python figure5d/code/run_q18_flock.py
  flock_env/bin/python figure5d/code/run_q18_flock.py --limit 6
"""
import json
import time
from datetime import UTC, datetime

import duckdb
import pandas as pd

from q18_common import (BASE_URL, DUCKDB_PATH, PROXY_MODEL, QUERIES, QUERY_IDS, base_config, check_proxy, missing_count,
                        new_batch, parse_args, proxy_key, sample_ids, verify_candidates, versions, write_json,
                        write_result)

MODEL_ARGS = {'model_parameters': {'temperature': 0.0}}
# One tuple per request, like the other systems. FlockMTL's default batching puts many tweets into one
# prompt, and the model then tends to give the same answer for all of them.
BATCH_SIZE = 1
MODEL_SPEC = f"{{'model_name': 'gemma12b', 'batch_size': {BATCH_SIZE}}}"
CANDIDATES = {
    'q18': ("SELECT t.TweetID, t.text FROM sm.twitter t JOIN sm.location l ON t.LocationID = l.LocationID "
            "WHERE l.Country IN ('United States', 'Canada', 'United Kingdom') "
            "AND Sentiment >= 3.0 AND Reach > 1000 AND t.TweetID IS NOT NULL"),
}
# Sema's prompt wording; the tweet is passed as a context column named "tweet text" instead of "{text}".
CONTEXT_NAME = 'tweet text'
PROMPTS = {
    k: {'filter': QUERIES[k]['filter'].replace('{text}', 'the tweet text'),
        'map': QUERIES[k]['map'].replace('"{text}"', 'the tweet text')}
    for k in QUERY_IDS
}
CONTEXT = f"[{{'data': text, 'name': '{CONTEXT_NAME}'}}]"


def q(v):
    return "'" + str(v).replace("'", "''") + "'"


def main():
    args = parse_args('flock')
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
    print('Candidate tweet IDs match the label files.', flush=True)

    batch = new_batch('flock', args)
    write_json(batch / 'configuration.json', base_config(
        'flock', args, extension='flockmtl (community)', model_args=MODEL_ARGS, batch_size=BATCH_SIZE,
        batch_size_note='Default batching degenerates with Gemma-3-12B (uniform true/false); set to 1.',
        flock_prompts={k: PROMPTS[k] for k in args.queries}, context_column_name=CONTEXT_NAME,
        variant_note='Sema wording with a named context column, batch_size=1.',
        versions=versions('duckdb', 'pandas', 'numpy', 'scikit-learn'),
        fresh_in_memory_connection_per_query=True,
        query_note='Reconstructed from the original Sema SQL; no original FlockMTL query is available. '
                   'Candidates materialised, then llm_filter + llm_complete with context_columns. '
                   "llm_filter output ('true'/'false' strings) materialised and compared explicitly."))
    print(f'Results directory: {batch}', flush=True)
    rows = []
    for run in range(1, args.runs + 1):
        out = batch / str(run)
        out.mkdir()
        print(f'\n=== Run {run}/{args.runs} ===', flush=True)
        for k in args.queries:
            started = datetime.now(UTC).isoformat()
            with duckdb.connect() as con:
                con.execute('LOAD flockmtl')
                con.execute(f'CREATE SECRET (TYPE OPENAI, API_KEY {q(key)}, BASE_URL {q(BASE_URL)})')
                con.execute(f"CREATE MODEL('gemma12b', {q(PROXY_MODEL)}, 'openai', {json.dumps(MODEL_ARGS)})")
                con.register('cand_in', cands[k])
                con.execute('CREATE TEMP TABLE candidates AS SELECT * FROM cand_in')
                con.unregister('cand_in')
                t0 = time.perf_counter()
                # llm_filter returns the strings 'true'/'false'; used directly in WHERE it keeps nothing,
                # so materialise the decision and compare explicitly.
                con.execute(f"""CREATE TEMP TABLE decisions AS SELECT TweetID, text,
                    llm_filter({MODEL_SPEC},
                               {{'prompt': {q(PROMPTS[k]['filter'])}, 'context_columns': {CONTEXT}}}) AS keep
                    FROM candidates""")
                con.execute("""CREATE TEMP TABLE kept AS SELECT TweetID, text FROM decisions
                    WHERE lower(trim(CAST(keep AS VARCHAR))) = 'true'""")
                t_filter = time.perf_counter() - t0
                con.execute('SELECT TweetID AS twitter_id, keep FROM decisions').fetchdf().to_csv(
                    out / f'{k}_filter_decisions.csv', index=False)
                res = con.execute(f"""SELECT TweetID AS twitter_id,
                    llm_complete({MODEL_SPEC},
                                 {{'prompt': {q(PROMPTS[k]['map'])}, 'context_columns': {CONTEXT}}}) AS type
                    FROM kept""").fetchdf()
                elapsed = time.perf_counter() - t0
            res = write_result(res, out / f'{k}_result.csv')
            write_json(out / f'{k}_execution.json', {
                'run': run, 'query': k, 'started_utc': started, 'filter_seconds': t_filter,
                'execution_seconds': elapsed, 'status': 'query_completed', 'candidates': len(cands[k]),
                'selected_tweets': len(res), 'missing_types': missing_count(res['type'])})
            print(f'{k}: {len(res)} tweets selected in {elapsed:.1f}s', flush=True)
            rows.append({'run': run, 'query': k, 'selected': len(res), 'execution_seconds': elapsed})
            pd.DataFrame(rows).to_csv(batch / 'execution_per_run.csv', index=False)
    print(f'\nSaved results to: {batch}', flush=True)


if __name__ == '__main__':
    main()
