"""Create further report figures from audited run data, not fabricated samples."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
COMMIT = '07e22b2015b84e7c1f17ca7aebe4e9eb6e0bdce0'


def extract_split(directory):
    metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf8'))
    manifest = json.loads((directory / 'dataset-manifests.json').read_text(encoding='utf8'))
    partitions = json.loads((directory / 'splits.json').read_text(encoding='utf8'))['splits']
    samples = manifest['train']['samples']
    if metadata['git_commit'] != COMMIT or metadata['config']['seed'] != 42 or len(samples) != 26640:
        raise ValueError('expected historical 4x4 seed 42')
    seen = set()
    counts = {}
    for split in ('train', 'validation', 'defense'):
        indices = partitions[split]
        if len(indices) != len(set(indices)) or any(not 0 <= i < len(samples) for i in indices) or seen.intersection(indices):
            raise ValueError('invalid, duplicate, or overlapping split index')
        seen.update(indices)
        counts[split] = Counter(samples[i]['label'] for i in indices)
    if len(seen) != len(samples) or [len(partitions[s]) for s in ('train', 'validation', 'defense')] != [18600, 5280, 2760]:
        raise ValueError('unexpected split coverage')
    with (REPORTS / 'split-class-counts-4x4.csv').open('w', encoding='utf8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['commit', 'seed', 'label', 'train', 'validation', 'defense'])
        for label in range(43):
            w.writerow([COMMIT, 42, label, *(counts[s][label] for s in ('train', 'validation', 'defense'))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path, help='seed-42 run folder with metadata, manifest and split')
    args = parser.parse_args()
    if args.extract:
        extract_split(args.extract)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'path', 'font.size': 11})
    with (REPORTS / 'split-class-counts-4x4.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 43 or any(r['commit'] != COMMIT or r['seed'] != '42' for r in rows):
        raise ValueError('invalid split-count source')
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    bottom = [0] * 43
    labels = list(range(43))
    for key, name, color in (('train', 'Train', '#3167a5'), ('validation', 'Validation', '#d88739'), ('defense', 'Defense', '#478253')):
        counts = [int(r[key]) for r in rows]
        ax.bar(labels, counts, bottom=bottom, color=color, label=name)
        bottom = [a + b for a, b in zip(bottom, counts)]
    ax.set(xlabel='Nhãn lớp GTSRB', ylabel='Số ảnh', title='Phân bố lớp sau chia theo track — seed 42')
    ax.set_xticks(labels)
    ax.tick_params(axis='x', labelsize=7)
    ax.legend(ncol=3)
    ax.grid(axis='y', alpha=.2)
    fig.savefig(REPORTS / 'split-class-distribution-42.svg')
    plt.close(fig)

    with (REPORTS / 'ba44-4x4-metrics.csv').open(encoding='utf8', newline='') as f:
        metrics = list(csv.DictReader(f))
    if len(metrics) != 9 or any(r['commit'] != COMMIT for r in metrics):
        raise ValueError('expected nine historical 4x4 metric rows')
    values = {(int(r['seed']), r['model']): r for r in metrics}
    if set(values) != {(s, m) for s in (42, 123, 2026) for m in ('clean', 'attack', 'defense')}:
        raise ValueError('incomplete seed/model set')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, constrained_layout=True)
    models = ('clean', 'attack', 'defense')
    for ax, metric in zip(axes, ('ca', 'asr')):
        for seed, color in zip((42, 123, 2026), ('#3167a5', '#ce6a32', '#478253')):
            ax.plot(range(3), [100 * float(values[(seed, m)][metric]) for m in models],
                    marker='o', color=color, label=f'Seed {seed}', linewidth=1.8)
        ax.set_xticks(range(3), ['Clean', 'Attack', 'Defense'])
        ax.set(title='CA trên test sạch' if metric == 'ca' else 'ASR trên test non-target', ylim=(0, 105))
        ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel('Tỷ lệ (%)')
    axes[1].legend(loc='center right', fontsize=9)
    fig.suptitle('Kết quả 4×4 lịch sử theo từng seed')
    fig.savefig(REPORTS / 'metrics-by-seed-4x4.svg')
    plt.close(fig)

    attack = values[(42, 'attack')]
    ca_n, ca_ok = int(attack['ca_n']), int(attack['ca_correct'])
    asr_n, asr_ok = int(attack['asr_n']), int(attack['asr_success'])
    if (ca_n, ca_ok, asr_n, asr_ok) != (12630, 5948, 12570, 11675):
        raise ValueError('unexpected metric counts')
    fig, ax = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
    for y, ok, total, color in [(1, ca_ok, ca_n, '#3167a5'), (0, asr_ok, asr_n, '#bf543e')]:
        ax.barh(y, ok, color=color, height=.45)
        ax.barh(y, total - ok, left=ok, color='#d9e1e7', height=.45)
        ax.text(ok / 2, y, f'{ok:,}'.replace(',', '.'), color='white', ha='center', va='center', fontweight='bold')
        ax.text(ok + (total - ok) / 2, y, f'{total-ok:,}'.replace(',', '.'), color='#243a50', ha='center', va='center')
    ax.set_yticks([1, 0], ['CA: dự đoán đúng', 'ASR: dự đoán target'])
    ax.set(xlabel='Số ảnh', title='Ví dụ tử số / mẫu số — attack seed 42')
    ax.text(.01, -.18, 'Màu đậm: tử số  |  Màu nhạt: phần còn lại', transform=ax.transAxes, fontsize=10)
    fig.savefig(REPORTS / 'metric-counts-example-42.svg')
    plt.close(fig)

    with (REPORTS / 'e2-per-run.csv').open(encoding='utf8', newline='') as f:
        e2 = list(csv.DictReader(f))
    if {float(r['ratio']) for r in e2} != {.01, .05, .10} or any(r['commit'] != 'c9578f40a33aeeb8792aa4cbd0705e904ec75242' for r in e2):
        raise ValueError('unexpected E2 source')
    fig, ax = plt.subplots(figsize=(8, 3.8), constrained_layout=True)
    fractions = (.01, .05, .10)
    amounts = [round(r * 18600) for r in fractions]
    ax.bar(['1%', '5%', '10%'], amounts, color=['#74a1d1', '#477fb8', '#225989'], width=.58)
    ax.bar_label(ax.containers[0], padding=3)
    ax.set(xlabel='Tỷ lệ poisoning trên train', ylabel='Số ảnh được chọn', title='Quy mô poisoning trong các run E2')
    ax.set_ylim(0, 2200)
    ax.grid(axis='y', alpha=.2)
    fig.savefig(REPORTS / 'e2-poison-counts.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
