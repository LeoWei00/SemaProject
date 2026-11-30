"""Radar chart for Figure 5(d) Q18 from evaluate_q18.py's summary, styled like the paper:
radial axis 0.2-1.0, the paper's axis order, its line styles/markers, no fill, legend on top.

  sema_env/bin/python figure5d/code/plot_figure5d.py               # metrics/q18_final_metrics_summary.csv
  sema_env/bin/python figure5d/code/plot_figure5d.py --tag smoke6  # scratch/metrics/q18_smoke6_...
Writes figures/figure5d_reproduced.* (PNG and SVG); non-final tags go to scratch/figures/.
"""
import argparse
import math

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from q18_common import FIGURES, METRICS, SCRATCH  # noqa: E402
# Paper legend order and styles: Lotus b--o, Sema r:^, FlockMTL g-.s, Palimpzest y-D
SYSTEMS = [
    ('Lotus', 'lotus', dict(color='blue', linestyle='--', marker='o')),
    ('Sema', 'sema', dict(color='red', linestyle=':', marker='^')),
    ('FlockMTL', 'flock', dict(color='green', linestyle='-.', marker='s')),
    ('Palimpzest', 'palimpzest', dict(color='#bcbd22', linestyle='-', marker='D')),
]
# Paper axis order, counter-clockwise from 3 o'clock
AXES = ['filter_acc', 'filter_pre', 'filter_rec', 'filter_f1', 'map_weighted_f1', 'map_macro_f1', 'map_micro_f1']
R_MIN = 0.2
PANELS = {'q18': ('d', 'Q18')}

plt.rcParams.update({'font.family': 'serif',
                     'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix'})


def draw(ax, sub, panel, title):
    angles = [2 * math.pi * i / len(AXES) for i in range(len(AXES))]
    closed = angles + angles[:1]
    for name, key, style in SYSTEMS:
        row = sub[sub['system'] == key]
        if row.empty:
            continue
        vals = [float(row.iloc[0][a]) for a in AXES]
        vals = [R_MIN if math.isnan(v) else max(v, R_MIN) for v in vals]
        ax.plot(closed, vals + vals[:1], linewidth=1.3, markersize=5, label=name, **style)
    ax.set_xticks(angles)
    ax.set_xticklabels(AXES, fontsize=11)
    ax.set_ylim(R_MIN, 1.0)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.4', '0.6', '0.8', '1.0'], fontsize=11)
    ax.set_rlabel_position(20)
    ax.grid(color='#c8c8c8', linewidth=0.6)
    ax.set_title(f'({panel})  {title}', y=-0.22, fontsize=14)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default='final')
    args = p.parse_args()
    final = args.tag == 'final'
    metrics_dir = METRICS if args.tag in ('final', 'flock-current') else SCRATCH / 'metrics'
    summary = pd.read_csv(metrics_dir / f'q18_{args.tag}_metrics_summary.csv')
    summary = summary[summary.stat == 'mean']
    suffix = '' if final else f'_{args.tag}'
    panel_dir = FIGURES if final else SCRATCH / 'figures'
    panel_dir.mkdir(parents=True, exist_ok=True)

    for q, (panel, title) in PANELS.items():
        sub = summary[summary['query'] == q]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(5, 5.4), subplot_kw={'projection': 'polar'})
        draw(ax, sub, panel, title)
        fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=4, frameon=True, fontsize=10)
        fig.subplots_adjust(top=0.82, bottom=0.14)
        for ext in ('png', 'svg'):
            out = panel_dir / f'figure5{panel}_reproduced{suffix}.{ext}'
            fig.savefig(out, dpi=300, bbox_inches='tight')
            print(f'Saved: {out}')
        plt.close(fig)


if __name__ == '__main__':
    main()
