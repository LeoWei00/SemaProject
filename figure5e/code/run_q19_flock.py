"""Figure 5(e): FlockMTL rewrite of the Sema Q19 query (the authors did not publish their FlockMTL query).

llm_filter for the semantic predicate, llm_reduce for the semantic aggregate; the keyword column is passed
as a context column named "keywords", so "{p.Keyword}" is replaced by "the keywords" in the prompts.
Candidates (structured part of Q19) are materialised first, so the LLM only sees the 789 candidate papers.
The model is Gemma-3 12B through FlockMTL's OpenAI provider pointed at Ollama's OpenAI-compatible endpoint
(FlockMTL's native 'ollama' provider failed to parse llm_reduce responses).

Both operators use FlockMTL's default batching (max_batch_size 4). llm_filter talks to Ollama directly.
llm_reduce goes through docker/flock_schema_compat_proxy.py (127.0.0.1:11439, start it first), which drops
minItems/maxItems from FlockMTL's response schema. Ollama enforces llm_reduce's "maxItems": 1 strictly, and
Gemma-3 12B then never closes its JSON string, so llm_reduce returns NULL. The authors' vLLM backend evidently did
not enforce it: their published FlockMTL output is the summary of a single paper, i.e. FlockMTL's items[0] of a
per-row list. See figure5e/README.md, "FlockMTL investigation".

  ~/miniforge3/envs/sema-v2/bin/python -I docker/flock_schema_compat_proxy.py &
  ~/miniforge3/envs/sema-v2/bin/python figure5e/code/run_q19_flock.py
  ~/miniforge3/envs/sema-v2/bin/python figure5e/code/run_q19_flock.py --limit 6
Earlier configuration (supplementary results/flock-strict-bs1/):
  ... run_q19_flock.py --filter-batch-size 1 --reduce-batch-size 1000 --strict-schema
"""
import json
import time
import urllib.request
from datetime import UTC, datetime

import duckdb
import pandas as pd

from q19_common import (MODEL, OLLAMA_V1, PARQUET_DIR, SEMA_AGG, SEMA_FILTER, base_config, check_ollama, new_batch,
                        parse_args, sample_ids, verify_candidates, versions, warm_up, write_agg_result,
                        write_filter_result, write_json)

MODEL_ARGS = {'model_parameters': {'temperature': 0.0}}
COMPAT_PROXY_V1 = 'http://127.0.0.1:11439/v1'  # docker/flock_schema_compat_proxy.py
COMPAT_SECRET = 'flock_reduce_compat'


CANDIDATES = f"""SELECT p.Id, p.Keyword FROM read_parquet('{PARQUET_DIR / 'Paper.parquet'}') p
JOIN read_parquet('{PARQUET_DIR / 'Journal.parquet'}') j ON j.Id = p.JournalId
WHERE p.Year BETWEEN 2000 AND 2011 AND j.ShortName IN ('TODS','VLDB','TKDE','JDM','DKE') AND p.Keyword IS NOT NULL"""
CONTEXT = "[{'data': Keyword, 'name': 'keywords'}]"
PROMPTS = {'filter': SEMA_FILTER.replace('{p.Keyword}', 'the keywords'),
           'agg': SEMA_AGG.replace(': {p.Keyword}.', '.')}


def q(v):
    return "'" + str(v).replace("'", "''") + "'"


def spec(batch_size=None, secret=None):
    parts = ["'model_name': 'gemma12b'"]
    if batch_size:
        parts.append(f"'max_batch_size': {batch_size}")
    if secret:
        parts.append(f"'secret_name': {q(secret)}")
    return '{' + ', '.join(parts) + '}'


def check_compat_proxy():
    try:
        urllib.request.urlopen(COMPAT_PROXY_V1.removesuffix('/v1') + '/api/version', timeout=10).read()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f'start docker/flock_schema_compat_proxy.py first ({COMPAT_PROXY_V1} unreachable)') from exc


def connect(cands, strict):
    con = duckdb.connect()
    con.execute('LOAD flock')
    con.execute(f"CREATE SECRET (TYPE OPENAI, API_KEY 'ollama', BASE_URL {q(OLLAMA_V1)})")
    con.execute(f"CREATE SECRET {COMPAT_SECRET} (TYPE OPENAI, API_KEY 'ollama', "
                f"BASE_URL {q(OLLAMA_V1 if strict else COMPAT_PROXY_V1)})")
    con.execute(f"CREATE MODEL('gemma12b', {q(MODEL)}, 'openai', {json.dumps(MODEL_ARGS)})")
    con.register('cand_in', cands)
    con.execute('CREATE TEMP TABLE candidates AS SELECT * FROM cand_in')
    con.unregister('cand_in')
    return con


def filter_sql(filter_spec):
    # llm_filter returns the strings 'true'/'false'; materialise the decision and compare explicitly.
    return f"""CREATE TEMP TABLE decisions AS SELECT Id, Keyword,
        llm_filter({filter_spec}, {{'prompt': {q(PROMPTS['filter'])}, 'context_columns': {CONTEXT}}}) AS keep
        FROM candidates"""


def main():
    def extra(p):
        p.add_argument('--filter-batch-size', type=int, default=None, help="default: FlockMTL's own (4)")
        p.add_argument('--reduce-batch-size', type=int, default=None, help="default: FlockMTL's own (4)")
        p.add_argument('--strict-schema', action='store_true',
                       help='send llm_reduce straight to Ollama (maxItems enforced) instead of via the compat proxy')
        p.add_argument('--system', default=None, help='results/<system>/ (default derived from the options)')
    args = parse_args('flock', extra)
    filter_spec = spec(args.filter_batch_size)
    reduce_spec = spec(args.reduce_batch_size, COMPAT_SECRET)
    system = args.system or '-'.join(['flock'] + (['strict'] if args.strict_schema else [])
                                     + ([f'fbs{args.filter_batch_size}'] if args.filter_batch_size else [])
                                     + ([f'rbs{args.reduce_batch_size}'] if args.reduce_batch_size else []))
    check_ollama()
    if not args.strict_schema:
        check_compat_proxy()
    with duckdb.connect() as c:
        cands = c.execute(CANDIDATES).fetchdf().astype(object)
    verify_candidates(cands['Id'], args.limit)
    if args.limit:
        cands = cands[cands['Id'].astype(str).isin(set(sample_ids(args.limit)))].reset_index(drop=True)
    print(f'Candidate paper IDs match q19_all_ids.csv ({len(cands)} candidates).', flush=True)
    warm_up()
    with duckdb.connect() as c:
        c.execute('LOAD flock')
        flock_version = c.execute("SELECT extension_version FROM duckdb_extensions() WHERE extension_name='flock'"
                                  ).fetchone()[0]

    batch = new_batch(system, args)
    write_json(batch / 'configuration.json', base_config(
        system, args, extension=f'flock (FlockMTL community extension) {flock_version}', provider='openai (OpenAI-compatible Ollama endpoint)', provider_base_url=OLLAMA_V1,
        provider_note="flock's native 'ollama' provider failed in llm_reduce (\"Failed to parse streaming response\").",
        model_args=MODEL_ARGS, filter_model_spec=filter_spec, reduce_model_spec=reduce_spec,
        filter_endpoint=OLLAMA_V1, reduce_endpoint=OLLAMA_V1 if args.strict_schema else COMPAT_PROXY_V1,
        reduce_schema_note=('Ollama enforces FlockMTL\'s response schema (items: minItems=maxItems=1)'
                            if args.strict_schema else
                            'docker/flock_schema_compat_proxy.py removes minItems/maxItems from the response schema '
                            '(vLLM-like); prompt, model, temperature and responses unchanged'),
        flock_prompts=PROMPTS, context_column_name='keywords',
        versions=versions('duckdb', 'pandas', 'numpy'), fresh_in_memory_connection_per_query=True,
        query_note='Reconstructed from the original Sema SQL; no original FlockMTL query is available. '
                   'Candidates materialised, then llm_filter (+ llm_reduce for the full query).'))
    print(f'Results directory: {batch}', flush=True)
    rows = []
    for run in range(1, args.runs + 1):
        out = batch / str(run)
        out.mkdir()
        print(f'\n=== Run {run}/{args.runs} ===', flush=True)
        for kind in ('filter', 'full'):
            started = datetime.now(UTC).isoformat()
            with connect(cands, args.strict_schema) as con:
                t0 = time.perf_counter()
                con.execute(filter_sql(filter_spec))
                con.execute("CREATE TEMP TABLE kept AS SELECT Id, Keyword FROM decisions "
                            "WHERE lower(trim(CAST(keep AS VARCHAR))) = 'true'")
                t_filter = time.perf_counter() - t0
                kept = con.execute('SELECT Id FROM kept ORDER BY Id').fetchdf()
                con.execute('SELECT Id AS id, keep FROM decisions').fetchdf().to_csv(
                    out / f'q19_{kind}_filter_decisions.csv', index=False)
                info = {'filter_seconds': t_filter, 'selected_papers': len(kept)}
                if kind == 'filter':
                    elapsed = t_filter
                    write_filter_result(kept['Id'], out / 'q19_filter_result.csv')
                else:
                    text = con.execute(f"""SELECT llm_reduce({reduce_spec},
                        {{'prompt': {q(PROMPTS['agg'])}, 'context_columns': {CONTEXT}}}) FROM kept""").fetchone()[0]
                    elapsed = time.perf_counter() - t0
                    text = '' if text is None else str(text)
                    write_agg_result(text, out / 'q19_result.csv')
                    info['response_chars'] = len(text)
            write_json(out / f'q19_{kind}_execution.json', {
                'run': run, 'query': f'q19_{kind}', 'started_utc': started, 'execution_seconds': elapsed,
                'status': 'query_completed', 'candidates': len(cands), **info})
            print(f'q19_{kind}: {info} in {elapsed:.1f}s', flush=True)
            rows.append({'run': run, 'query': f'q19_{kind}', 'execution_seconds': elapsed, **info})
            pd.DataFrame(rows).to_csv(batch / 'execution_per_run.csv', index=False)
    print(f'\nSaved results to: {batch}', flush=True)


if __name__ == '__main__':
    main()
