"""Metrics for Figure 5(d) Q18, using the authors' calculate_metrics.py functions.

Radar axes -> evaluator:
  filter_acc / pre / rec / f1   -> calculate_binary_classification_metrics (universe = qXX_all.csv)
  map_macro / micro / weighted  -> calculate_classification_metrics on predicted ∩ labelled tweets

  sema_env/bin/python figure5d/code/evaluate_q18.py                 # latest full batch of each system (q18_<N>runs_*;
                                                        # FlockMTL: the q18_legacy-6f0dc7c-bs1_* batch)
  sema_env/bin/python figure5d/code/evaluate_q18.py --tag flock-current   # supplementary: all systems' latest
                                                        # q18_<N>runs_* batch, i.e. FlockMTL on the current build
  sema_env/bin/python figure5d/code/evaluate_q18.py --tag smoke6    # latest dry-run batches instead
Also scores the authors' own results (sema_experiment/filter_map/results) for comparison.
"""
import argparse
import importlib.util
import math

import pandas as pd

from q18_common import ARCHIVE, LABELS_DIR, METRICS, QUERY_IDS, RESULTS, ROOT, SCRATCH

FULL_TAGS = ('final', 'flock-current')  # read results/ and write metrics/; other tags use scratch/
EVALUATOR = ARCHIVE / 'results' / 'calculate_metrics.py'
SYSTEMS = ['sema', 'lotus', 'flock', 'palimpzest']
AXES = ['filter_acc', 'filter_pre', 'filter_rec', 'filter_f1', 'map_macro_f1', 'map_micro_f1', 'map_weighted_f1']


def load_evaluator():
    spec = importlib.util.spec_from_file_location('sema_filter_map_metrics', EVALUATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_pairs(path):
    df = pd.read_csv(path, dtype=str)
    if df.shape[1] < 2:
        df = df.reindex(columns=[df.columns[0], 'type'])
    df = df.iloc[:, :2]
    df.columns = ['twitter_id', 'type']
    df['twitter_id'] = df['twitter_id'].str.strip()
    return df


def score(ev, q, pred_path):
    all_ids = pd.read_csv(LABELS_DIR / 'all' / f'{q}_all.csv', dtype=str)['twitter_id'].str.strip().tolist()
    labels = read_pairs(LABELS_DIR / 'label' / f'{q}_label.csv')
    pred = read_pairs(pred_path)
    b = ev.calculate_binary_classification_metrics(all_ids, labels['twitter_id'].tolist(), pred['twitter_id'].tolist())
    merged = pd.merge(pred, labels, on='twitter_id', suffixes=('_pred', '_gt'))
    row = {'filter_acc': b['accuracy'], 'filter_pre': b['precision'], 'filter_rec': b['recall'],
           'filter_f1': b['f1_score'], 'selected': len(pred), 'evaluated_for_map': len(merged)}
    if len(merged):
        c = ev.calculate_classification_metrics(merged['type_gt'].tolist(), merged['type_pred'].tolist())
        row.update(map_macro_f1=c['f1_macro'], map_micro_f1=c['f1_micro'], map_weighted_f1=c['f1_weighted'])
    else:
        row.update(map_macro_f1=math.nan, map_micro_f1=math.nan, map_weighted_f1=math.nan)
    return row


# FlockMTL's final batch comes from run_q18_flock_legacy.py (build 6f0dc7c, batch size 1).
# --tag flock-current scores the run_q18_flock.py batch (current build 0b0e4dd) instead.
FINAL_PATTERN = {'flock': 'q18_legacy-6f0dc7c-bs1_[0-9]*runs_*'}


def latest_batch(system, tag):
    if tag == 'final':
        pattern = FINAL_PATTERN.get(system, 'q18_[0-9]*runs_*')
    elif tag == 'flock-current':
        pattern = 'q18_[0-9]*runs_*'
    else:
        pattern = f'q18_{tag}_*'
    base = RESULTS if tag in FULL_TAGS else SCRATCH / 'results'
    found = sorted((base / system).glob(pattern), key=lambda p: p.name.rsplit('_', 2)[-2:])
    return found[-1] if found else None


def summarise(per_run):
    g = per_run.groupby(['system', 'query'])
    mean = g[AXES].mean().reset_index().assign(stat='mean')
    std = g[AXES].std(ddof=1).reset_index().assign(stat='std_dev_sample')
    runs = g.size().rename('runs').reset_index()
    return pd.concat([mean, std]).merge(runs, on=['system', 'query']).sort_values(['query', 'system', 'stat'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='final', help="'final' (latest full batch per system) or e.g. 'smoke6'")
    args = p.parse_args()
    ev = load_evaluator()

    rows = []
    for system in SYSTEMS:
        batch = latest_batch(system, args.tag)
        if batch is None:
            print(f'{system}: no q18_{args.tag}_* batch yet')
            continue
        print(f'{system}: {batch.relative_to(ROOT)}')
        for run_dir in sorted(d for d in batch.iterdir() if d.is_dir()):
            for q in QUERY_IDS:
                f = run_dir / f'{q}_result.csv'
                if f.is_file():
                    rows.append({'system': system, 'query': q, 'run': run_dir.name, 'batch': batch.name,
                                 **score(ev, q, f)})
    if rows:
        per_run = pd.DataFrame(rows)
        summary = summarise(per_run)
        out_dir = METRICS if args.tag in FULL_TAGS else SCRATCH / 'metrics'
        out_dir.mkdir(parents=True, exist_ok=True)
        per_run.to_csv(out_dir / f'q18_{args.tag}_metrics_per_run.csv', index=False)
        summary.to_csv(out_dir / f'q18_{args.tag}_metrics_summary.csv', index=False)
        print('\n=== Reproduced (mean over runs) ===')
        print(summary[summary.stat == 'mean'][['query', 'system', 'runs', *AXES]].round(3).to_string(index=False))

    # Authors' results: sema / lotus in 1,2,3; flock a single run.
    auth = []
    base = ARCHIVE / 'results'
    for system, runs in (('sema', ['1', '2', '3']), ('lotus', ['1', '2', '3']), ('flock', [None])):
        for run in runs:
            for q in QUERY_IDS:
                f = base / system / (run or '') / f'{q}_result.csv'
                if f.is_file():
                    auth.append({'system': system, 'query': q, 'run': run or '1', **score(ev, q, f)})
    if auth:
        a = summarise(pd.DataFrame(auth))
        a.to_csv(METRICS / 'q18_authors_metrics_summary.csv', index=False)
        print("\n=== Authors' own results (mean over runs) ===")
        print(a[a.stat == 'mean'][['query', 'system', 'runs', *AXES]].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
