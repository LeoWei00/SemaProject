"""Figure 5(f): run the authors' original Sema queries q20_filter.sql and q20.sql (Sema@duckdb-dev, a86cb62)
inside the `sema-v2` Docker container, against Gemma-3 12B on Ollama.
The binary is built from duckdb-dev plus docker/patches/sema_agg_finalize_context.patch (see README).

  ~/miniforge3/envs/sema-v2/bin/python figure5f/code/run_q20_sema.py              # 3 runs
  ~/miniforge3/envs/sema-v2/bin/python figure5f/code/run_q20_sema.py --limit 6    # dry run on 6 papers
Requires docker/ollama_relay.py to be running (container -> Ollama).
"""
import io
import subprocess
import time
from datetime import UTC, datetime

import pandas as pd

from q20_common import (ARCHIVE, CONTAINER, CONTAINER_ROOT, DUCKDB_PATH, MODEL, ROOT, SEMA_BIN, SEMA_LLM_URL,
                        base_config, check_ollama, new_batch, parse_args, sample_ids, sha256, verify_candidates,
                        warm_up, write_agg_result, write_filter_result, write_json)

QUERY_FILES = {'filter': ARCHIVE / 'queries' / 'sema' / 'q20_filter.sql', 'full': ARCHIVE / 'queries' / 'sema' / 'q20.sql'}
OUTPUT_NAME = {'filter': 'q20_filter_result.csv', 'full': 'q20_result.csv'}
STRUCTURED = ("SELECT p.Id FROM Paper p JOIN Conference c ON p.ConferenceId = c.Id SEMI JOIN ("
              "SELECT DISTINCT pa.PaperId FROM PaperAuthor pa WHERE pa.AuthorId IS NOT NULL "
              "AND (LOWER(COALESCE(pa.Affiliation,'')) LIKE '%institute%' OR LOWER(pa.Affiliation) LIKE '%laboratory%' "
              "OR LOWER(pa.Affiliation) LIKE '%research center%')) f "
              "ON p.Id = f.PaperId AND p.Keyword IS NOT NULL AND length(p.Keyword) > 0;")
MARKER = 'AND length(p.Keyword) > 0'
PATCH = ROOT / 'docker' / 'patches' / 'sema_agg_finalize_context.patch'


def c(path):
    """Host path under ROOT -> path inside the container."""
    return f'{CONTAINER_ROOT}/{path.relative_to(ROOT)}'


def q(v):
    return "'" + str(v).replace("'", "''") + "'"


def run_sql(sql, workdir=None, extra=()):
    cmd = ['docker', 'exec', '-i']
    if workdir is not None:
        cmd += ['-w', c(workdir)]
    cmd += [CONTAINER, SEMA_BIN, '-readonly', '-bail', *extra, c(DUCKDB_PATH)]
    r = subprocess.run(cmd, input=sql, text=True, encoding='utf-8', errors='replace', capture_output=True)
    return r.returncode, r.stdout, r.stderr


def query_text(kind, limit):
    sql = QUERY_FILES[kind].read_text(encoding='utf-8')
    if sql.count(MARKER) != 1:
        raise ValueError(f'Unexpected structure in {QUERY_FILES[kind].name}')
    if limit:
        ids = ', '.join(str(int(i)) for i in sample_ids(limit))
        sql = sql.replace(MARKER, f'{MARKER} AND p.Id IN ({ids})', 1)
    return sql


def main():
    args = parse_args('sema')
    check_ollama()
    code, out, err = run_sql(STRUCTURED, extra=('-csv', '-header'))
    if code:
        raise RuntimeError(f'preflight failed: {err}')
    verify_candidates(pd.read_csv(io.StringIO(out), dtype=str)['Id'], args.limit)
    print('Candidate paper IDs match q20_all_ids.csv.', flush=True)
    warm_up()

    batch = new_batch('sema', args)
    version = subprocess.check_output(['docker', 'exec', CONTAINER, SEMA_BIN, '--version'], text=True).strip()
    commit = subprocess.check_output(['docker', 'exec', CONTAINER, 'git', '-C', '/work/Sema', 'rev-parse', 'HEAD'],
                                     text=True).strip()
    dirty = subprocess.check_output(['docker', 'exec', CONTAINER, 'git', '-C', '/work/Sema', 'diff', '--stat'],
                                    text=True).strip().splitlines()
    write_json(batch / 'configuration.json', base_config(
        'sema', args, sema_repo='https://github.com/BITQiKangK/Sema (branch duckdb-dev)', sema_commit=commit,
        sema_version=version, sema_container=CONTAINER,
        sema_patch=str(PATCH.relative_to(ROOT)), sema_patch_sha256=sha256(PATCH),
        sema_patch_note='duckdb-dev never forwards ClientContext to aggregate finalize, so every sem_agg query '
                        'aborts (INTERNAL Error: optional pointer not set). The patch only forwards the context.',
        sema_build_dirty_files=dirty, sema_llm_url=SEMA_LLM_URL,
        sema_settings={'llm_model': MODEL, 'llm_url': SEMA_LLM_URL, 'llm_api_key': 'ollama (ignored by Ollama)'},
        query_files={k: str(v.relative_to(ROOT)) for k, v in QUERY_FILES.items()},
        query_sha256={k: sha256(v) for k, v in QUERY_FILES.items()}, fresh_process_per_query=True,
        query_note='Original Sema SQL from sema_experiment/filter_aggregate/queries/sema, unchanged '
                   '(dry runs add a p.Id IN (...) restriction). Sema defaults otherwise.'))
    print(f'Results directory: {batch}', flush=True)
    settings = f"SET llm_model = {q(MODEL)};\nSET llm_url = {q(SEMA_LLM_URL)};\nSET llm_api_key = 'ollama';\n"
    rows = []
    for run in range(1, args.runs + 1):
        out_dir = batch / str(run)
        out_dir.mkdir()
        print(f'\n=== Run {run}/{args.runs} ===', flush=True)
        for kind in ('filter', 'full'):
            started = datetime.now(UTC).isoformat()
            t0 = time.perf_counter()
            code, stdout, stderr = run_sql(settings + query_text(kind, args.limit) + '\n', out_dir)
            elapsed = time.perf_counter() - t0
            (out_dir / f'q20_{kind}_stdout.log').write_text(stdout, encoding='utf-8')
            (out_dir / f'q20_{kind}_stderr.log').write_text(stderr, encoding='utf-8')
            produced = out_dir / OUTPUT_NAME[kind]
            ok = code == 0 and produced.is_file()
            info = {}
            if ok:
                raw = produced.rename(out_dir / OUTPUT_NAME[kind].replace('.csv', '_raw.csv'))
                df = pd.read_csv(raw, dtype=str, keep_default_na=False)
                if kind == 'filter':
                    info['selected_papers'] = len(write_filter_result(df['id'], produced))
                else:
                    res = write_agg_result(df[['ConferenceId', 'trends']], produced)
                    info['groups'] = len(res)
                    info['error_responses'] = int(res['trends'].str.startswith('ERROR:').sum())
            write_json(out_dir / f'q20_{kind}_execution.json', {
                'run': run, 'query': f'q20_{kind}', 'started_utc': started, 'execution_seconds': elapsed,
                'return_code': code, 'status': 'query_completed' if ok else 'failed', **info})
            if not ok:
                raise RuntimeError(f'Run {run} q20_{kind} failed; see {out_dir / f"q20_{kind}_stderr.log"}')
            print(f'q20_{kind}: {info} in {elapsed:.1f}s', flush=True)
            rows.append({'run': run, 'query': f'q20_{kind}', 'execution_seconds': elapsed, **info})
            pd.DataFrame(rows).to_csv(batch / 'execution_per_run.csv', index=False)
    print(f'\nSaved results to: {batch}', flush=True)


if __name__ == '__main__':
    main()
