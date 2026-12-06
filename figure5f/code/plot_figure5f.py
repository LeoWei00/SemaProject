"""Radar chart for Figure 5(f) Q20 from evaluate_q20.py's summary, styled like the paper:
radial axis 0-1.0 (ticks 0.2-1.0), the paper's axis order, its line styles/markers, no fill, legend on top.

  ~/miniforge3/envs/sema-v2/bin/python figure5f/code/plot_figure5f.py               # metrics/q20_final_metrics_summary.csv
  ~/miniforge3/envs/sema-v2/bin/python figure5f/code/plot_figure5f.py --tag smoke6  # scratch/metrics/...
Writes figures/figure5f_reproduced.{png,svg} and figures/figure5f_vs_authors.{png,svg}
(left: authors' published results re-scored with their evaluator, right: this reproduction).
Non-final tags go to scratch/figures/.
"""
import argparse
import math

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from q20_common import FIGURES, METRICS, SCRATCH  # noqa: E402

# Paper legend order and styles: Lotus b--o, Sema r:^, FlockMTL g-.s, Palimpzest y-D.
SYSTEMS = [
    ('Lotus', 'lotus', dict(color='blue', linestyle='--', marker='o')),
    ('Sema', 'sema', dict(color='red', linestyle=':', marker='^')),
]
# FlockMTL is absent from the paper's Q20 panel (the paper reports it cannot run Q19/Q20 reliably) and
# Palimpzest has no semantic aggregate, so neither is run here. The supplementary 'lotus-aligned' variant
# (LOTUS on Sema's candidate set) is drawn only in figure5f_supplementary_lotus_aligned.*.
ALIGNED = ('Lotus (aligned candidates)', 'lotus-aligned', dict(color='purple', linestyle='-', marker='x'))
# Paper axis order, counter-clockwise from 3 o'clock
AXES = ['filter_acc', 'filter_pre', 'filter_rec', 'filter_f1', 'agg_similarity', 'agg_overlap']
Q, PANEL, TITLE = 'q20', 'f', 'Q20'

plt.rcParams.update({'font.family': 'serif',
                     'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix'})


def draw(ax, sub, title, systems=None):
    angles = [2 * math.pi * i / len(AXES) for i in range(len(AXES))]
    closed = angles + angles[:1]
    for name, key, style in (systems or SYSTEMS):
        row = sub[sub['system'] == key]
        if row.empty:
            continue
        vals = [float(row.iloc[0][a]) for a in AXES]
        vals = [0.0 if math.isnan(v) else v for v in vals]
        ax.plot(closed, vals + vals[:1], linewidth=1.3, markersize=5, label=name, **style)
    ax.set_xticks(angles)
    ax.set_xticklabels(AXES, fontsize=11)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=10)
    ax.set_rlabel_position(20)
    ax.grid(color='#c8c8c8', linewidth=0.6)
    ax.set_title(title, y=-0.22, fontsize=14)


def save(fig, stem, out_dir):
    for ext in ('png', 'svg'):
        out = out_dir / f'{stem}.{ext}'
        fig.savefig(out, dpi=300, bbox_inches='tight')
        print(f'Saved: {out}')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='final')
    args = p.parse_args()
    final = args.tag == 'final'
    metrics_dir = METRICS if final else SCRATCH / 'metrics'
    out_dir = FIGURES if final else SCRATCH / 'figures'
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = '' if final else f'_{args.tag}'

    summary = pd.read_csv(metrics_dir / f'{Q}_{args.tag}_metrics_summary.csv')
    sub = summary[(summary.stat == 'mean') & (summary['query'] == Q)]
    fig, ax = plt.subplots(figsize=(5, 5.4), subplot_kw={'projection': 'polar'})
    draw(ax, sub, f'({PANEL})  {TITLE}')
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=2, frameon=True, fontsize=10)
    fig.subplots_adjust(top=0.82, bottom=0.14)
    save(fig, f'figure5{PANEL}_reproduced{suffix}', out_dir)

    authors = METRICS / f'{Q}_authors_metrics_summary.csv'
    if final and authors.is_file():
        a = pd.read_csv(authors)
        a = a[(a.stat == 'mean') & (a['query'] == Q)]
        fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), subplot_kw={'projection': 'polar'})
        draw(axes[0], a, f'({PANEL})  {TITLE} - authors\' results')
        draw(axes[1], sub, f'({PANEL})  {TITLE} - reproduced (Ollama)')
        fig.legend(*axes[1].get_legend_handles_labels(), loc='upper center', ncol=2, frameon=True, fontsize=10)
        fig.subplots_adjust(top=0.82, bottom=0.14, wspace=0.45)
        save(fig, f'figure5{PANEL}_vs_authors', out_dir)

    if final and (sub['system'] == ALIGNED[1]).any():
        fig, ax = plt.subplots(figsize=(5, 5.4), subplot_kw={'projection': 'polar'})
        draw(ax, sub, f'({PANEL})  {TITLE} - supplementary', SYSTEMS + [ALIGNED])
        fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=2, frameon=True, fontsize=9)
        fig.subplots_adjust(top=0.80, bottom=0.14)
        save(fig, f'figure5{PANEL}_supplementary_lotus_aligned', out_dir)


if __name__ == '__main__':
    main()
