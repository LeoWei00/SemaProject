"""Figure 5(d): run the original Sema query q18.sql through the LiteLLM proxy.

  sema_env/bin/python figure5d/code/run_q18_sema.py              # 3 runs
  sema_env/bin/python figure5d/code/run_q18_sema.py --limit 6    # dry run on 6 tweets per query
"""
import io
import subprocess
import time
from datetime import UTC, datetime

import pandas as pd

from q18_common import (ARCHIVE, QUERY_IDS, DUCKDB_PATH, SEMA_BIN, SEMA_DIR, BASE_URL, PROXY_MODEL, base_config, check_proxy,
                        missing_count, new_batch, parse_args, proxy_key, sample_ids, sha256, verify_candidates,
                        versions, write_json, write_result)

QUERY_FILES = {q: ARCHIVE / 'queries' / 'sema' / f'{q}.sql' for q in QUERY_IDS}
STRUCTURED = {
    'q18': ("SELECT t.TweetID FROM twitter t JOIN location l ON t.LocationID = l.LocationID "
            "WHERE l.Country IN ('United States', 'Canada', 'United Kingdom') "
            "AND Sentiment >= 3.0 AND Reach > 1000 AND t.TweetID IS NOT NULL"),
}


def q(v):
    return "'" + str(v).replace("'", "''") + "'"


def run_sql(sql, cwd, key, extra=()):
    r = subprocess.run([str(SEMA_BIN), '-readonly', '-bail', *extra, str(DUCKDB_PATH)], input=sql, text=True,
                       encoding='utf-8', errors='replace', cwd=cwd, capture_output=True)
    return r.returncode, r.stdout.replace(key, '[REDACTED]'), r.stderr.replace(key, '[REDACTED]')


def query_text(qid, limit):
    sql = QUERY_FILES[qid].read_text(encoding='utf-8')
    if limit:
        ids = ', '.join(q(i) for i in sample_ids(qid, limit))
        marker = 'AND t.TweetID IS NOT NULL'
        if marker not in sql:
            raise ValueError(f'Cannot restrict {qid}.sql for a dry run')
        sql = sql.replace(marker, f'{marker} AND t.TweetID IN ({ids})', 1)
    return sql


def main():
    args = parse_args('sema')
    check_proxy()
    key = proxy_key()
    for qid in args.queries:
        code, out, err = run_sql(STRUCTURED[qid] + ';', None, key, extra=('-csv', '-header'))
        if code:
            raise RuntimeError(f'{qid} preflight failed: {err}')
        verify_candidates(qid, pd.read_csv(io.StringIO(out), dtype=str)['TweetID'], args.limit)
    print('Candidate tweet IDs match the label files.', flush=True)

    batch = new_batch('sema', args)
    commit = subprocess.check_output(['git', '-C', str(SEMA_DIR), 'rev-parse', 'HEAD'], text=True).strip()
    write_json(batch / 'configuration.json', base_config(
        'sema', args, sema_commit=commit,
        sema_version=subprocess.check_output([str(SEMA_BIN), '--version'], text=True).strip(),
        query_files={k: str(QUERY_FILES[k]) for k in args.queries},
        query_sha256={k: sha256(QUERY_FILES[k]) for k in args.queries},
        versions=versions('pandas', 'litellm'), fresh_process_per_query=True,
        query_note='Original Sema SQL from sema_experiment/filter_map/queries/sema, unchanged '
                   '(dry runs add a TweetID IN (...) restriction).'))
    print(f'Results directory: {batch}', flush=True)
    settings = f"SET llm_model = {q(PROXY_MODEL)};\nSET llm_url = {q(BASE_URL + '/chat/completions')};\n" \
               f"SET llm_api_key = {q(key)};\n"
    rows = []
    for run in range(1, args.runs + 1):
        out = batch / str(run)
        out.mkdir()
        print(f'\n=== Run {run}/{args.runs} ===', flush=True)
        for qid in args.queries:
            started = datetime.now(UTC).isoformat()
            t0 = time.perf_counter()
            code, stdout, stderr = run_sql(settings + query_text(qid, args.limit) + '\n', out, key)
            elapsed = time.perf_counter() - t0
            (out / f'{qid}_stdout.log').write_text(stdout, encoding='utf-8')
            (out / f'{qid}_stderr.log').write_text(stderr, encoding='utf-8')
            raw = out / f'{qid}_result.csv'
            ok = code == 0 and raw.is_file()
            if ok:
                raw = raw.rename(out / f'{qid}_raw.csv')
                res = write_result(pd.read_csv(raw, dtype=str), out / f'{qid}_result.csv')
            write_json(out / f'{qid}_execution.json', {
                'run': run, 'query': qid, 'started_utc': started, 'execution_seconds': elapsed,
                'return_code': code, 'status': 'query_completed' if ok else 'failed',
                'selected_tweets': len(res) if ok else None,
                'missing_types': missing_count(res['type']) if ok else None})
            if not ok:
                raise RuntimeError(f'Run {run} {qid} failed; see {out / (qid + "_stderr.log")}')
            print(f'{qid}: {len(res)} tweets selected in {elapsed:.1f}s', flush=True)
            rows.append({'run': run, 'query': qid, 'selected': len(res), 'execution_seconds': elapsed})
            pd.DataFrame(rows).to_csv(batch / 'execution_per_run.csv', index=False)
    print(f'\nSaved results to: {batch}', flush=True)


if __name__ == '__main__':
    main()
