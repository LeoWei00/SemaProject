"""Figure 5(c): Palimpzest rewrite of the Sema Q17 query (no original Palimpzest query exists).

sem_filter + sem_map on the candidate tweets, MinTime policy (paper §7.1).

  palimpzest_env/bin/python figure5c/code/run_q17_palimpzest.py
  palimpzest_env/bin/python figure5c/code/run_q17_palimpzest.py --limit 6
"""
import os
import time
from datetime import UTC, datetime

import pandas as pd

from q17_common import (BASE_URL, PROXY_MODEL, QUERIES, base_config, check_proxy, load_candidates, missing_count,
                        new_batch, parse_args, proxy_key, restrict, verify_candidates, versions, write_json,
                        write_result)

MAX_WORKERS = 8
CATEGORIES = {
    'q17': ('data breach, unauthorized access, encryption weakness, compliance violation, identity theft, '
            'service vulnerability, configuration error, monitoring concerns, other'),
}
PROMPTS = {
    'q17': {'filter': QUERIES['q17']['filter'].replace('{text}', 'the tweet text'),
            'map': QUERIES['q17']['map'].replace('"{text}"', 'the tweet text')},
}


def main():
    args = parse_args('palimpzest')
    check_proxy()
    key = proxy_key()
    os.environ['OPENAI_API_KEY'] = key
    os.environ['VLLM_API_KEY'] = key
    import litellm
    import palimpzest as pz
    from pydantic import BaseModel, Field, create_model

    litellm.cache = None
    schemas = {k: create_model(f'{k.upper()}Type', __base__=BaseModel,
                               type=(str, Field(description=f'Exactly one category from [{CATEGORIES[k]}]. '
                                                            'No explanations.'))) for k in args.queries}
    data = {}
    for k in args.queries:
        df = load_candidates(k)
        verify_candidates(k, df['TweetID'], args.limit)
        data[k] = restrict(df, k, args.limit)
    print('Candidate tweet IDs match the label files.', flush=True)

    batch = new_batch('palimpzest', args)
    write_json(batch / 'configuration.json', base_config(
        'palimpzest', args, policy='MinTime', execution_strategy='parallel', max_workers=MAX_WORKERS,
        palimpzest_prompts={k: PROMPTS[k] for k in args.queries}, client_response_cache='disabled',
        versions=versions('palimpzest', 'litellm', 'pandas', 'numpy', 'scikit-learn'),
        query_note='Reconstructed from the original Sema SQL; no original Palimpzest query is available. '
                   'sem_filter then sem_map with a one-field output schema.'))
    print(f'Results directory: {batch}', flush=True)
    rows = []
    for run in range(1, args.runs + 1):
        out = batch / str(run)
        out.mkdir()
        print(f'\n=== Run {run}/{args.runs} ===', flush=True)
        for k in args.queries:
            started = datetime.now(UTC).isoformat()
            records = [{'twitter_id': str(r.TweetID), 'text': str(r.text)} for r in data[k].itertuples(index=False)]
            previous = os.getcwd()
            os.chdir(out)
            try:
                model = pz.Model(f'openai/{PROXY_MODEL}', api_base=BASE_URL)
                ds = pz.MemoryDataset(id=f'{k}-{batch.name}-{run}', vals=records)
                ds = ds.sem_filter(PROMPTS[k]['filter'], depends_on=['text'])
                ds = ds.sem_map(schemas[k], desc=PROMPTS[k]['map'], depends_on=['text'])
                cfg = pz.QueryProcessorConfig(policy=pz.MinTime(), available_models=[model],
                                              execution_strategy='parallel', max_workers=MAX_WORKERS, verbose=False)
                t0 = time.perf_counter()
                frame = ds.run(cfg).to_df()
                elapsed = time.perf_counter() - t0
            finally:
                os.chdir(previous)
            if frame.empty:
                frame = pd.DataFrame(columns=['twitter_id', 'type'])
            res = write_result(frame[['twitter_id', 'type']], out / f'{k}_result.csv')
            write_json(out / f'{k}_execution.json', {
                'run': run, 'query': k, 'started_utc': started, 'execution_seconds': elapsed,
                'status': 'query_completed', 'candidates': len(records), 'selected_tweets': len(res),
                'missing_types': missing_count(res['type'])})
            print(f'{k}: {len(res)} tweets selected in {elapsed:.1f}s', flush=True)
            rows.append({'run': run, 'query': k, 'selected': len(res), 'execution_seconds': elapsed})
            pd.DataFrame(rows).to_csv(batch / 'execution_per_run.csv', index=False)
    print(f'\nSaved results to: {batch}', flush=True)


if __name__ == '__main__':
    main()
