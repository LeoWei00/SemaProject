"""Figure 5(f): the authors' original LOTUS queries (queries/lotus/q20_filter.py and q20.py) against
Gemma-3 12B on Ollama. Only the model endpoint changes: hosted_vllm/gemma-3-12b-it on localhost:8000 ->
hosted_vllm/gemma3:12b on the Ollama OpenAI-compatible endpoint (same LiteLLM provider route).

Note: the original LOTUS script differs from the Sema SQL in two places, both kept here:
  * the affiliation filter uses Author.Affiliation (Sema: PaperAuthor.Affiliation) -> 1,106 candidates,
    of which only 585 are in the 2,314-paper reference universe;
  * groups are kept with COUNT(*) > 3 (Sema: HAVING COUNT(*) >= 3).
--candidates sema runs the supplementary "lotus-aligned" variant instead: the same LOTUS operators on Sema's
candidate set and grouping threshold (stored under results/lotus-aligned/).

  ~/miniforge3/envs/sema-v2/bin/python figure5f/code/run_q20_lotus.py
  ~/miniforge3/envs/sema-v2/bin/python figure5f/code/run_q20_lotus.py --candidates sema
  ~/miniforge3/envs/sema-v2/bin/python figure5f/code/run_q20_lotus.py --limit 200
"""
import time
from datetime import UTC, datetime

import lotus
import pandas as pd
from lotus.models import LM

from q20_common import (ARCHIVE, FILTER, LOTUS_AGG, MODEL, OLLAMA_V1, PARQUET_DIR, ROOT, all_ids, base_config,
                        check_ollama, new_batch, parse_args, sample_ids, sha256, verify_candidates, versions, warm_up,
                        write_agg_result, write_filter_result, write_json)

ORIGINALS = {'filter': ARCHIVE / 'queries' / 'lotus' / 'q20_filter.py', 'full': ARCHIVE / 'queries' / 'lotus' / 'q20.py'}
LOTUS_MODEL = f'hosted_vllm/{MODEL}'


def load_original():
    """Structured part exactly as in queries/lotus/q20.py (paper id column: Id_x)."""
    paper_df = pd.read_parquet(PARQUET_DIR / 'Paper.parquet')
    conference_df = pd.read_parquet(PARQUET_DIR / 'Conference.parquet')
    paper_author_df = pd.read_parquet(PARQUET_DIR / 'PaperAuthor.parquet')
    author_df = pd.read_parquet(PARQUET_DIR / 'Author.parquet')
    paper_df = pd.merge(paper_df, conference_df, left_on='ConferenceId', right_on='Id', how='inner')
    paper_author_df = pd.merge(paper_author_df, author_df, left_on='AuthorId', right_on='Id', how='inner')
    paper_author_df = paper_author_df[paper_author_df['Affiliation_y'].str.contains(
        'institute|laboratory|research center', case=False, na=False)]
    paper_df = paper_df[paper_df['Id_x'].isin(paper_author_df['PaperId'])]
    paper_df = paper_df[paper_df['Keyword'].notnull()]
    paper_df = paper_df[paper_df['Keyword'].str.len() > 0]
    return paper_df


def load_sema_candidates():
    """Sema's structured part (PaperAuthor.Affiliation), same column layout as the original script."""
    paper_df = pd.read_parquet(PARQUET_DIR / 'Paper.parquet')
    conference_df = pd.read_parquet(PARQUET_DIR / 'Conference.parquet')
    paper_df = pd.merge(paper_df, conference_df, left_on='ConferenceId', right_on='Id', how='inner')
    keep = set(int(i) for i in all_ids())
    return paper_df[paper_df['Id_x'].isin(keep)]


def usage(lm):
    u = lm.stats.physical_usage
    return {f: getattr(u, f, None) for f in ('prompt_tokens', 'completion_tokens', 'total_tokens')}


def aggregate(filtered, min_count, strict):
    """HAVING step + sem_agg as in the original script (strict: COUNT > min_count, else COUNT >= min_count)."""
    if len(filtered) == 0:
        return pd.DataFrame(columns=['ConferenceId', 'trends'])
    counts = filtered.groupby('ConferenceId').size()
    valid = counts[counts > min_count].index if strict else counts[counts >= min_count].index
    if len(valid) == 0:
        return pd.DataFrame(columns=['ConferenceId', 'trends'])
    filtered = filtered[filtered['ConferenceId'].isin(valid)]
    agg_df = filtered.sem_agg(LOTUS_AGG, group_by='ConferenceId', suffix='output')
    return agg_df[['ConferenceId', 'output']]


def main():
    args = parse_args('lotus', lambda p: p.add_argument('--candidates', choices=['original', 'sema'],
                                                         default='original'))
    check_ollama()
    aligned = args.candidates == 'sema'
    system = 'lotus-aligned' if aligned else 'lotus'
    df = load_sema_candidates() if aligned else load_original()
    universe = set(all_ids())
    ids = set(df['Id_x'].astype(str))
    if aligned:
        verify_candidates(ids, args.limit)
    if args.limit:
        df = df[df['Id_x'].astype(str).isin(set(sample_ids(args.limit)))].reset_index(drop=True)
    cand_info = {'candidates': len(df), 'candidates_in_reference_universe': len(set(df['Id_x'].astype(str)) & universe),
                 'reference_universe': len(universe)}
    print(f'{system}: {cand_info}', flush=True)
    warm_up()
    lm = LM(model=LOTUS_MODEL, api_base=OLLAMA_V1, api_key='ollama', temperature=0.0)
    lotus.settings.configure(lm=lm, enable_cache=False)

    batch = new_batch(system, args)
    write_json(batch / 'configuration.json', base_config(
        system, args, lotus_model_string=LOTUS_MODEL, lotus_api_base=OLLAMA_V1, lotus_cache_enabled=False,
        candidate_set=args.candidates, having=('COUNT(*) >= 3' if aligned else 'COUNT(*) > 3 (original LOTUS script)'),
        candidate_info=cand_info,
        original_queries={k: str(v.relative_to(ROOT)) for k, v in ORIGINALS.items()},
        original_query_sha256={k: sha256(v) for k, v in ORIGINALS.items()},
        instructions={'filter': FILTER, 'agg': LOTUS_AGG},
        versions=versions('lotus-ai', 'litellm', 'pandas', 'numpy', 'pyarrow'),
        query_note=('Supplementary: LOTUS operators on Sema\'s candidate set and HAVING >= 3.' if aligned else
                    'Original LOTUS code (Author.Affiliation, HAVING > 3); only the LM endpoint differs.')))
    print(f'Results directory: {batch}', flush=True)
    rows = []
    for run in range(1, args.runs + 1):
        out = batch / str(run)
        out.mkdir()
        print(f'\n=== Run {run}/{args.runs} ===', flush=True)
        lm.reset_stats()
        started = datetime.now(UTC).isoformat()
        t0 = time.perf_counter()
        filtered = df.copy().sem_filter(FILTER, default=False)
        elapsed = time.perf_counter() - t0
        n = len(write_filter_result(filtered['Id_x'], out / 'q20_filter_result.csv'))
        info = {'run': run, 'query': 'q20_filter', 'started_utc': started, 'execution_seconds': elapsed,
                'status': 'query_completed', **cand_info, 'selected_papers': n, **usage(lm)}
        write_json(out / 'q20_filter_execution.json', info)
        rows.append(info)
        print(f'q20_filter: {n} papers selected in {elapsed:.1f}s', flush=True)

        lm.reset_stats()
        started = datetime.now(UTC).isoformat()
        t0 = time.perf_counter()
        filtered = df.copy().sem_filter(FILTER, default=False)
        res = aggregate(filtered, 3, strict=not aligned)
        elapsed = time.perf_counter() - t0
        res = write_agg_result(res, out / 'q20_result.csv')
        info = {'run': run, 'query': 'q20_full', 'started_utc': started, 'execution_seconds': elapsed,
                'status': 'query_completed', **cand_info, 'selected_papers': len(filtered), 'groups': len(res),
                **usage(lm)}
        write_json(out / 'q20_full_execution.json', info)
        rows.append(info)
        print(f'q20_full: {len(res)} conference groups in {elapsed:.1f}s', flush=True)
        pd.DataFrame(rows).drop(columns=['started_utc']).to_csv(batch / 'execution_per_run.csv', index=False)
    print(f'\nSaved results to: {batch}', flush=True)


if __name__ == '__main__':
    main()
