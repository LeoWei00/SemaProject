import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'reproduction_results'

SYSTEMS = {
    'LOTUS': ('lotus', '#2455c3'),
    'Sema': ('sema', '#dc252f'),
    'Palimpzest': ('palimpzest', '#cb9900'),
    'FlockMTL': ('flock', '#15864b'),
}

METRICS = {
    'subset_accuracy': 'Subset accuracy',
    'micro_f1': 'Micro F1',
    'jaccard_micro': 'Micro Jaccard',
    'macro_f1': 'Macro F1',
    'jaccard_macro': 'Macro Jaccard',
}


def load_means(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = {row['metric']: float(row['mean']) for row in csv.DictReader(file)}
    values = [rows[key] for key in METRICS]
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError(f'Invalid metric values in {path}')
    return values


def main():
    angles = [2 * math.pi * i / len(METRICS) for i in range(len(METRICS))]
    closed_angles = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})
    fig.subplots_adjust(left=0.17, right=0.83, top=0.81, bottom=0.16)

    for name, (folder, color) in SYSTEMS.items():
        candidates = sorted((RESULTS / folder).glob('q15_3runs_*/metrics_summary.csv'))
        if not candidates:
            raise FileNotFoundError(f'No completed Q15 metrics summary found for {name} in {RESULTS / folder}')
        path = candidates[-1]
        print(f'{name}: {path}')
        values = load_means(path)
        closed_values = values + values[:1]
        ax.plot(closed_angles, closed_values, color=color, linewidth=2, marker='o', markersize=5, label=name)
        ax.fill(closed_angles, closed_values, color=color, alpha=0.08)

    ax.set_xticks(angles)
    ax.set_xticklabels(list(METRICS.values()), fontsize=11)
    ax.tick_params(axis='x', pad=14)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9, color='#555555')
    ax.set_rlabel_position(22.5)
    ax.grid(color='#bcc3cc', linewidth=0.8)
    ax.spines['polar'].set_color('#858c95')

    fig.suptitle('Q15 — Reproduced query accuracy', fontsize=18, fontweight='bold', y=0.96)
    fig.text(0.5, 0.91, 'Figure 5(a) reproduction · Mean of three runs per system', ha='center', fontsize=11, color='#555555')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, fontsize=10, columnspacing=1.1)

    for extension in ('png', 'svg'):
        output = ROOT / f'figure5a_reproduced.{extension}'
        fig.savefig(output, dpi=300, bbox_inches='tight')
        print(f'Saved: {output}')

    plt.show()


if __name__ == '__main__':
    main()
