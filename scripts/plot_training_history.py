"""Visualize historical 4x4 training histories and dataset split counts."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
COMMIT = '07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0'
SEEDS = (42, 123, 2026)
COLORS = ('#3167a5', '#ce6a32', '#478253')
FIELDS = ('commit', 'run_id', 'seed', 'stage', 'epoch', 'loss', 'validation_ca')


def extract(raw):
    """Extract run histories after checking metadata against the 4x4 protocol."""
    records = []
    for metadata in sorted(raw.glob('*/metadata.json')):
        info = json.loads(metadata.read_text(encoding='utf8'))
        config = info['config']
        if (info['git_commit'] != COMMIT or config['seed'] not in SEEDS
                or config['patch_size'] != 4 or config['poison_fraction'] != .1
                or config['epochs'] != 20 or config['defense_epochs'] != 5):
            raise ValueError(f'unexpected protocol in {metadata}')
        for stage, expected in (('clean', 20), ('attack', 20), ('defense', 5)):
            history = json.loads((metadata.parent / f'{stage}-history.json').read_text(encoding='utf8'))
            if [x['epoch'] for x in history] != list(range(1, expected + 1)):
                raise ValueError(f'unexpected epoch sequence: {metadata}, {stage}')
            for row in history:
                records.append(dict(commit=COMMIT, run_id=info['run_id'], seed=config['seed'],
                                    stage=stage, epoch=row['epoch'], loss=row['loss'],
                                    validation_ca=row['validation_ca']))
    if len(records) != 135 or {r['seed'] for r in records} != set(SEEDS):
        raise ValueError('expected all three historical seeds and 135 epochs')
    with (REPORTS / 'history-4x4.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path, help='directories extracted from the three original run artifacts')
    args = parser.parse_args()
    if args.extract:
        extract(args.extract)
    with (REPORTS / 'history-4x4.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 135 or any(row['commit'] != COMMIT for row in rows):
        raise ValueError('wrong history source')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'path', 'font.size': 11})
    for metric, title, ylabel, filename in (
        ('validation_ca', 'CA validation qua từng epoch', 'CA validation (%)', 'training-validation-4x4.svg'),
        ('loss', 'Loss trung bình khi huấn luyện', 'Loss', 'training-loss-4x4.svg'),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
        for ax, stage in zip(axes, ('clean', 'attack')):
            for seed, color in zip(SEEDS, COLORS):
                series = [r for r in rows if r['stage'] == stage and int(r['seed']) == seed]
                series.sort(key=lambda r: int(r['epoch']))
                if [int(r['epoch']) for r in series] != list(range(1, 21)):
                    raise ValueError('missing or duplicate training epochs')
                y = [float(r[metric]) * (100 if metric == 'validation_ca' else 1) for r in series]
                ax.plot(range(1, 21), y, color=color, label=f'Seed {seed}', linewidth=1.8)
            ax.set(title='Clean' if stage == 'clean' else 'Attack', xlabel='Epoch')
            ax.grid(alpha=.25)
        axes[0].set_ylabel(ylabel)
        axes[1].legend(fontsize=9)
        fig.suptitle(title)
        fig.savefig(REPORTS / filename)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 4), constrained_layout=True)
    for seed, color in zip(SEEDS, COLORS):
        series = [r for r in rows if r['stage'] == 'defense' and int(r['seed']) == seed]
        series.sort(key=lambda r: int(r['epoch']))
        if [int(r['epoch']) for r in series] != list(range(1, 6)):
            raise ValueError('missing or duplicate defense epochs')
        ax.plot(range(1, 6), [100 * float(r['validation_ca']) for r in series],
                color=color, marker='o', label=f'Seed {seed}', linewidth=1.8)
    ax.set(xlabel='Epoch fine-tuning', ylabel='CA validation (%)', title='CA validation trong clean fine-tuning')
    ax.set_xticks(range(1, 6))
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(REPORTS / 'defense-validation-4x4.svg')
    plt.close(fig)

    audit = json.loads((REPORTS / 'gtsrb-dataset-audit.json').read_text(encoding='utf8'))
    sizes = audit['split_sizes']
    if sizes != {'train': 18600, 'validation': 5280, 'defense': 2760}:
        raise ValueError('unexpected split')
    fig, ax = plt.subplots(figsize=(9, 2.8), constrained_layout=True)
    left = 0
    for name, key, color in [('Train', 'train', '#3167a5'), ('Validation', 'validation', '#d88739'), ('Defense', 'defense', '#478253')]:
        count = sizes[key]
        ax.barh(['Train gốc'], [count], left=left, color=color, height=.4, label=f'{name}: {count:,}'.replace(',', '.'))
        left += count
    ax.set(xlabel='Số ảnh', title='Phân chia train gốc theo track — seed 42', xlim=(0, 26640))
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.30), ncol=3, frameon=False)
    fig.savefig(REPORTS / 'gtsrb-split-42.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
