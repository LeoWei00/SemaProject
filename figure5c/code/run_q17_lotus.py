"""Figure 5(c): original LOTUS query (queries/lotus/q17.py) through the LiteLLM proxy.

  lotus_env/bin/python figure5c/code/run_q17_lotus.py
  lotus_env/bin/python figure5c/code/run_q17_lotus.py --limit 6
"""
import time
from datetime import UTC, datetime

import lotus
import pandas as pd
from lotus.models import LM

from q17_common import (ARCHIVE, BASE_URL, PROXY_MODEL, base_config, check_proxy, load_candidates, missing_count,
                        new_batch, parse_args, proxy_key, restrict, sha256, verify_candidates, versions, write_json,
                        write_result)

# Instructions as written in the original LOTUS script.
INSTRUCTIONS = {
    'q17': {
        'filter': ('Tweets with content as {text} discuss security concerns, privacy issues, data protection, '
                   'cybersecurity threats, authentication problems, or confidentiality matters related to AWS services'),
        'map': ('Based on the tweet content :"{text}", identify the main type of security or privacy concern being '
                'expressed.\nClassify it into one of the categories like [data breach, unauthorized access, encryption '
                'weakness, compliance violation, identity theft, service vulnerability, configuration error, '
                'monitoring concerns, other].\nOutput only the category that best fits the tweet, without any other '
                'text or reasoning.'),
    },
}
ORIGINALS = {q: ARCHIVE / 'queries' / 'lotus' / f'{q}.py' for q in INSTRUCTIONS}


def usage(lm):
    u = lm.stats.physical_usage
    return {f: getattr(u, f, None) for f in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'total_cost')}


def main():
    args = parse_args('lotus')
    check_proxy()
    data = {}
    for qid in args.queries:
        df = load_candidates(qid)
        verify_candidates(qid, df['TweetID'], args.limit)
        data[qid] = restrict(df, qid, args.limit)
    print('Candidate tweet IDs match the label files.', flush=True)
    lm = LM(model=f'openai/{PROXY_MODEL}', api_base=BASE_URL, api_key=proxy_key(), temperature=0.0)
    lotus.settings.configure(lm=lm, enable_cache=False)

    batch = new_batch('lotus', args)
    write_json(batch / 'configuration.json', base_config(
        'lotus', args, lotus_model_string=f'openai/{PROXY_MODEL}', lotus_cache_enabled=False,
        original_query_sha256={k: sha256(ORIGINALS[k]) for k in args.queries},
        instructions={k: INSTRUCTIONS[k] for k in args.queries},
        versions=versions('lotus-ai', 'litellm', 'pandas', 'numpy', 'pyarrow', 'scikit-learn'),
        query_note='Original LOTUS sem_filter(default=False) + sem_map; model switched from local vLLM to the proxy.'))
    print(f'Results directory: {batch}', flush=True)
    rows = []
    for run in range(1, args.runs + 1):
        out = batch / str(run)
        out.mkdir()
        print(f'\n=== Run {run}/{args.runs} ===', flush=True)
        for qid in args.queries:
            lm.reset_stats()
            started = datetime.now(UTC).isoformat()
            t0 = time.perf_counter()
            filtered = data[qid].copy().sem_filter(INSTRUCTIONS[qid]['filter'], default=False)
            mapped = filtered.sem_map(INSTRUCTIONS[qid]['map'])
            elapsed = time.perf_counter() - t0
            res = write_result(mapped[['TweetID', '_map']], out / f'{qid}_result.csv')
            write_json(out / f'{qid}_execution.json', {
                'run': run, 'query': qid, 'started_utc': started, 'execution_seconds': elapsed,
                'status': 'query_completed', 'candidates': len(data[qid]), 'selected_tweets': len(res),
                'missing_types': missing_count(res['type']), 'lotus_usage': usage(lm)})
            print(f'{qid}: {len(res)} tweets selected in {elapsed:.1f}s', flush=True)
            rows.append({'run': run, 'query': qid, 'selected': len(res), 'execution_seconds': elapsed,
                         **usage(lm)})
            pd.DataFrame(rows).to_csv(batch / 'execution_per_run.csv', index=False)
    print(f'\nSaved results to: {batch}', flush=True)


if __name__ == '__main__':
    main()
