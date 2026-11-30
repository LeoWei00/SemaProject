from pathlib import Path
import csv
import math

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIGURE_DIR = Path(__file__).resolve().parent
RESULTS = FIGURE_DIR / 'reproduction_results'

SYSTEMS = [
    ('Lotus', 'lotus', dict(color='blue', linestyle='--', marker='o')),
    ('Sema', 'sema', dict(color='red', linestyle=':', marker='^')),
    ('FlockMTL', 'flock', dict(color='green', linestyle='-.', marker='s')),
    ('Palimpzest', 'palimpzest', dict(color='#bcbd22', linestyle='-', marker='D')),
]

METRICS = {
    'filter_accuracy': 'filter_acc',
    'filter_precision': 'filter_pre',
    'filter_recall': 'filter_rec',
    'filter_f1': 'filter_f1',
    'map_precision': 'map_pre',
    'map_recall': 'map_rec',
    'map_f1': 'map_f1',
    'map_semantic_similarity': 'map_similarity',
}
QUERY = 'q16'
PANEL = 'b'
R_MIN = 0.0

plt.rcParams.update({'font.family': 'serif',
                     'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix'})


def load_means(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        rows = {row['metric']: float(row['mean']) for row in csv.DictReader(file)}
    values = [rows[key] for key in METRICS]
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError(f'Invalid metric values in {path}')
    return values


def latest_summary(folder):
    pattern = f'{QUERY}_1run_*/metrics_summary.csv' if folder == 'flock' else f'{QUERY}_3runs_*/metrics_summary.csv'
    candidates = sorted((RESULTS / folder).glob(pattern))
    if not candidates:
        raise FileNotFoundError(f'No metrics summary matching {pattern} in {RESULTS / folder}')
    return candidates[-1]


def draw(ax):
    angles = [2 * math.pi * i / len(METRICS) for i in range(len(METRICS))]
    closed = angles + angles[:1]
    for name, folder, style in SYSTEMS:
        path = latest_summary(folder)
        print(f'{name}: {path}')
        values = load_means(path)
        ax.plot(closed, values + values[:1], linewidth=1.3, markersize=5, label=name, **style)
    ax.set_xticks(angles)
    ax.set_xticklabels(list(METRICS.values()), fontsize=11)
    ax.tick_params(axis='x', pad=9)
    for angle, label in zip(angles, ax.get_xticklabels()):
        horizontal = math.cos(angle)
        label.set_horizontalalignment('left' if horizontal > 0.35 else 'right' if horizontal < -0.35 else 'center')
    ax.set_ylim(R_MIN, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=11)
    ax.set_rlabel_position(20)
    ax.grid(color='#c8c8c8', linewidth=0.6)
    ax.set_title(f'({PANEL})  {QUERY.upper()}', y=-0.22, fontsize=14)


def main():
    fig, ax = plt.subplots(figsize=(5, 5.4), subplot_kw={'projection': 'polar'})
    draw(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=4, frameon=True, fontsize=10)
    fig.subplots_adjust(top=0.82, bottom=0.14)
    for ext in ('png', 'svg'):
        output = FIGURE_DIR / f'figure5{PANEL}_reproduced.{ext}'
        fig.savefig(output, dpi=300, bbox_inches='tight')
        print(f'Saved: {output}')
    plt.close(fig)


if __name__ == '__main__':
    main()
