"""Metrics for Figure 5(f) Q20, computed with the authors' own evaluator functions
(Sema/sema_experiment/filter_aggregate/results/calculate_metrics.py, imported unchanged).

Radar axes -> evaluator:
  filter_acc / pre / rec / f1  -> calculate_filter_metrics: universe = labels/all_ids/q20_all_ids.csv (2314),
                                  positives = labels/filtered_ids/q20_filtered_ids.csv (Gemma-3 27B reference)
  agg_similarity               -> calculate_aggregate_quality_metrics['mean_similarity']: per ConferenceId
                                  (inner join with labels/label/q20_label.csv, after the evaluator's own cleaning of
                                  reference rows), cosine similarity of all-MiniLM-L6-v2 embeddings, averaged
  agg_overlap                  -> calculate_aggregate_quality_metrics['mean_word_overlap']: |gt ∩ pred| / |gt| over
                                  lower-cased whitespace tokens, averaged over the matched conferences
The evaluator reads files from <RESULTS_DIR>/<method>/...; we point RESULTS_DIR/method at each run directory.

  ~/miniforge3/envs/sema-v2/bin/python figure5f/code/evaluate_q20.py               # latest full batch per system
  ~/miniforge3/envs/sema-v2/bin/python figure5f/code/evaluate_q20.py --tag smoke6  # latest dry-run batches
Also scores the authors' own results (sema_experiment/filter_aggregate/results) for comparison.
"""
import argparse
import contextlib
import importlib.util
import io

import pandas as pd

from q20_common import ARCHIVE, METRICS, RESULTS, ROOT, SCRATCH

EVALUATOR = ARCHIVE / 'results' / 'calculate_metrics.py'
SYSTEMS = ['sema', 'lotus', 'lotus-aligned']  # lotus-aligned: supplementary, not in the main panel
AXES = ['filter_acc', 'filter_pre', 'filter_rec', 'filter_f1', 'agg_similarity', 'agg_overlap']
EXTRA = ['agg_length_ratio', 'agg_matched_groups', 'groups', 'selected', 'tp', 'fp', 'fn', 'tn']
Q = 'q20'


def load_evaluator():
    spec = importlib.util.spec_from_file_location('sema_filter_aggregate_metrics', EVALUATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # loads all-MiniLM-L6-v2 (CPU)
    return mod


def score(ev, filter_dir, filter_method, agg_dir, agg_method, agg_run):
    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet):
        ev.RESULTS_DIR = filter_dir
        f = ev.calculate_filter_metrics(Q, filter_method)
        ev.RESULTS_DIR = agg_dir
        a = ev.calculate_aggregate_quality_metrics(Q, agg_method, agg_run)
    return {'filter_acc': f['accuracy'], 'filter_pre': f['precision'], 'filter_rec': f['recall'],
            'filter_f1': f['f1'], 'agg_similarity': a['mean_similarity'], 'agg_overlap': a['mean_word_overlap'],
            'agg_length_ratio': a['mean_length_ratio'], 'agg_matched_groups': a['num_samples'],
            'groups': groups(agg_dir / agg_method / str(agg_run) / f'{Q}_result.csv'),
            'selected': f['predicted_positive'],
            'tp': f['true_positives'], 'fp': f['false_positives'], 'fn': f['false_negatives'],
            'tn': f['true_negatives']}


def groups(path):
    return len(pd.read_csv(path)) if path.is_file() else None


def latest_batch(system, tag):
    if tag == 'final':
        base, pattern = RESULTS, f'{Q}_[0-9]*runs_*'
    else:
        base, pattern = SCRATCH / 'results', f'{Q}_{tag}_*'
    found = sorted((base / system).glob(pattern), key=lambda p: p.name.rsplit('_', 2)[-2:])
    return found[-1] if found else None


def summarise(per_run):
    g = per_run.groupby(['system', 'query'])
    mean = g[AXES + EXTRA].mean().reset_index().assign(stat='mean')
    std = g[AXES + EXTRA].std(ddof=1).reset_index().assign(stat='std_dev_sample')
    runs = g.size().rename('runs').reset_index()
    return pd.concat([mean, std]).merge(runs, on=['system', 'query']).sort_values(['query', 'system', 'stat'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='final', help="'final' (latest full batch per system) or e.g. 'smoke6'")
    args = p.parse_args()
    ev = load_evaluator()
    out_dir = METRICS if args.tag == 'final' else SCRATCH / 'metrics'
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for system in SYSTEMS:
        batch = latest_batch(system, args.tag)
        if batch is None:
            print(f'{system}: no {Q}_{args.tag} batch yet')
            continue
        print(f'{system}: {batch.relative_to(ROOT)}')
        for run_dir in sorted((d for d in batch.iterdir() if d.is_dir()), key=lambda d: int(d.name)):
            if (run_dir / f'{Q}_filter_result.csv').is_file() and (run_dir / f'{Q}_result.csv').is_file():
                rows.append({'system': system, 'query': Q, 'run': run_dir.name, 'batch': batch.name,
                             **score(ev, batch, run_dir.name, batch.parent, batch.name, run_dir.name)})
    if rows:
        per_run = pd.DataFrame(rows)
        summary = summarise(per_run)
        per_run.to_csv(out_dir / f'{Q}_{args.tag}_metrics_per_run.csv', index=False)
        summary.to_csv(out_dir / f'{Q}_{args.tag}_metrics_summary.csv', index=False)
        print('\n=== Reproduced (mean over runs) ===')
        print(summary[summary.stat == 'mean'][['system', 'runs', *AXES]].round(4).to_string(index=False))

    if args.tag != 'final':
        return
    # Authors' results: one filter-only run per system; aggregate runs 1-3 (no FlockMTL result for Q20).
    base = ARCHIVE / 'results'
    auth = []
    for system, runs in (('sema', ['1', '2', '3']), ('lotus', ['1', '2', '3'])):
        for run in runs:
            auth.append({'system': system, 'query': Q, 'run': run, **score(ev, base, system, base, system, int(run))})
    a = summarise(pd.DataFrame(auth))
    a.to_csv(METRICS / f'{Q}_authors_metrics_summary.csv', index=False)
    print("\n=== Authors' own results (mean over runs) ===")
    print(a[a.stat == 'mean'][['system', 'runs', *AXES]].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
