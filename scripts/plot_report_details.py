"""Create report figures from the saved GTSRB audit and E2 run-level CSV."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]
    report = root / 'reports'
    audit = json.loads((report / 'gtsrb-dataset-audit.json').read_text(encoding='utf8'))
    counts = audit['counts_by_class']
    labels = list(range(43))
    if any(set(counts[split]) != {str(i) for i in labels} for split in ('train', 'test')):
        raise ValueError('expected the 43 GTSRB class labels')
    train = [counts['train'][str(i)] for i in labels]
    test = [counts['test'][str(i)] for i in labels]
    if sum(train) != 26640 or sum(test) != 12630:
        raise ValueError('unexpected manifest counts')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'path'})
    fig, ax = plt.subplots(figsize=(11, 4.3), constrained_layout=True)
    ax.bar([i - .2 for i in labels], train, width=.4, label='Train gốc', color='#3167a5')
    ax.bar([i + .2 for i in labels], test, width=.4, label='Test', color='#d88739')
    ax.set(xlabel='Nhãn lớp GTSRB', ylabel='Số ảnh', title='Phân bố 43 lớp theo manifest')
    ax.set_xticks(labels)
    ax.tick_params(axis='x', labelsize=7)
    ax.grid(axis='y', alpha=.22)
    ax.legend()
    fig.savefig(report / 'gtsrb-class-distribution.svg')
    plt.close(fig)

    values = defaultdict(dict)
    with (report / 'e2-per-run.csv').open(newline='', encoding='utf8') as f:
        for row in csv.DictReader(f):
            if row['model'] in ('attack', 'defense'):
                key = (float(row['ratio']), int(row['seed']))
                if row['model'] in values[key]:
                    raise ValueError('duplicate E2 observation')
                metric = float(row['asr'])
                if not 0 <= metric <= 1:
                    raise ValueError('invalid ASR')
                values[key][row['model']] = 100 * metric
    ratios, seeds = (.01, .05, .1), (42, 123, 2026)
    if set(values) != {(r, s) for r in ratios for s in seeds} or any(set(v) != {'attack', 'defense'} for v in values.values()):
        raise ValueError('expected all nine paired E2 conditions')
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4), sharey=True, constrained_layout=True)
    for ax, ratio in zip(axes, ratios):
        for seed, color in zip(seeds, ('#3167a5', '#ce6a32', '#478253')):
            ax.plot([0, 1], [values[(ratio, seed)]['attack'], values[(ratio, seed)]['defense']],
                    marker='o', linewidth=2, label=f'Seed {seed}', color=color)
        ax.set_title(f'Poisoning {ratio:.0%}')
        ax.set_xticks([0, 1], ['Attack', 'Defense'])
        ax.set_ylim(0, 105)
        ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel('ASR trên test non-target (%)')
    axes[-1].legend(loc='lower right', fontsize=8)
    fig.suptitle('Thay đổi ASR sau clean fine-tuning theo từng seed')
    fig.savefig(report / 'e2-asr-by-seed.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
