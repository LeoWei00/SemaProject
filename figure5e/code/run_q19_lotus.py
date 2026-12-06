"""Figure 5(e): the authors' original LOTUS queries (queries/lotus/q19_filter.py and q19.py) against
Gemma-3 12B on Ollama. Only the model endpoint changes: hosted_vllm/gemma-3-12b-it on localhost:8000 ->
hosted_vllm/gemma3:12b on the Ollama OpenAI-compatible endpoint (same LiteLLM provider route).

  ~/miniforge3/envs/sema-v2/bin/python figure5e/code/run_q19_lotus.py
  ~/miniforge3/envs/sema-v2/bin/python figure5e/code/run_q19_lotus.py --limit 6
"""
import time
from datetime import UTC, datetime

import lotus
import pandas as pd
from lotus.models import LM

from q19_common import (ARCHIVE, LOTUS_AGG, LOTUS_FILTER, MODEL, OLLAMA_V1, ROOT, base_config, check_ollama,
                        load_candidates, new_batch, parse_args, sample_ids, sha256, verify_candidates, versions,
                        warm_up, write_agg_result, write_filter_result, write_json)

ORIGINALS = {'filter': ARCHIVE / 'queries' / 'lotus' / 'q19_filter.py', 'full': ARCHIVE / 'queries' / 'lotus' / 'q19.py'}
LOTUS_MODEL = f'hosted_vllm/{MODEL}'


def usage(lm):
    u = lm.stats.physical_usage
    return {f: getattr(u, f, None) for f in ('prompt_tokens', 'completion_tokens', 'total_tokens')}


def main():
    args = parse_args('lotus')
    check_ollama()
    df = load_candidates()
    verify_candidates(df['Id_x'], args.limit)
    if args.limit:
        df = df[df['Id_x'].astype(str).isin(set(sample_ids(args.limit)))].reset_index(drop=True)
    print(f'Candidate paper IDs match q19_all_ids.csv ({len(df)} candidates).', flush=True)
    warm_up()
    lm = LM(model=LOTUS_MODEL, api_base=OLLAMA_V1, api_key='ollama', temperature=0.0)
    lotus.settings.configure(lm=lm, enable_cache=False)

    batch = new_batch('lotus', args)
    write_json(batch / 'configuration.json', base_config(
        'lotus', args, lotus_model_string=LOTUS_MODEL, lotus_api_base=OLLAMA_V1, lotus_cache_enabled=False,
        original_queries={k: str(v.relative_to(ROOT)) for k, v in ORIGINALS.items()},
        original_query_sha256={k: sha256(v) for k, v in ORIGINALS.items()},
        instructions={'filter': LOTUS_FILTER, 'agg': LOTUS_AGG},
        versions=versions('lotus-ai', 'litellm', 'pandas', 'numpy', 'pyarrow'),
        query_note='Original LOTUS code: pandas structured filters, sem_filter(default=False), '
                   'sem_agg(suffix="output"); only the LM endpoint differs.'))
    print(f'Results directory: {batch}', flush=True)
    rows = []
    for run in range(1, args.runs + 1):
        out = batch / str(run)
        out.mkdir()
        print(f'\n=== Run {run}/{args.runs} ===', flush=True)
        # (1) q19_filter.py
        lm.reset_stats()
        started = datetime.now(UTC).isoformat()
        t0 = time.perf_counter()
        filtered = df.copy().sem_filter(LOTUS_FILTER, default=False)
        elapsed = time.perf_counter() - t0
        n = len(write_filter_result(filtered['Id_x'], out / 'q19_filter_result.csv'))
        info = {'run': run, 'query': 'q19_filter', 'started_utc': started, 'execution_seconds': elapsed,
                'status': 'query_completed', 'candidates': len(df), 'selected_papers': n, **usage(lm)}
        write_json(out / 'q19_filter_execution.json', info)
        rows.append(info)
        print(f'q19_filter: {n} papers selected in {elapsed:.1f}s', flush=True)
        # (2) q19.py
        lm.reset_stats()
        started = datetime.now(UTC).isoformat()
        t0 = time.perf_counter()
        filtered = df.copy().sem_filter(LOTUS_FILTER, default=False)
        agg = filtered.sem_agg(LOTUS_AGG, suffix='output')
        elapsed = time.perf_counter() - t0
        text = str(agg['output'].iloc[0])
        write_agg_result(text, out / 'q19_result.csv')
        info = {'run': run, 'query': 'q19_full', 'started_utc': started, 'execution_seconds': elapsed,
                'status': 'query_completed', 'candidates': len(df), 'selected_papers': len(filtered),
                'response_chars': len(text), **usage(lm)}
        write_json(out / 'q19_full_execution.json', info)
        rows.append(info)
        print(f'q19_full: {len(filtered)} papers aggregated in {elapsed:.1f}s', flush=True)
        pd.DataFrame(rows).drop(columns=['started_utc']).to_csv(batch / 'execution_per_run.csv', index=False)
    print(f'\nSaved results to: {batch}', flush=True)


if __name__ == '__main__':
    main()
