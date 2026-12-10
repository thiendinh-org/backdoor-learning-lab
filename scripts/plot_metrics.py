"""Render a grouped CA/ASR SVG from measured run-level CSV rows."""
import argparse
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean


def render(rows):
    grouped = defaultdict(lambda: {'ca': [], 'asr': []})
    seen = set()
    for row in rows:
        key = (row['seed'], row['model'])
        if key in seen:
            raise ValueError(f'duplicate seed/model: {key}')
        seen.add(key)
        if row['model'] not in {'clean', 'attack', 'defense'}:
            raise ValueError(f"unknown model: {row['model']}")
        for metric in ('ca', 'asr'):
            value = float(row[metric])
            if not 0 <= value <= 1:
                raise ValueError(f'invalid {metric}: {value}')
            grouped[row['model']][metric].append(value)
    if set(grouped) != {'clean', 'attack', 'defense'}:
        raise ValueError('expected clean, attack and defense')
    seeds = {seed for seed, _ in seen}
    if any((seed, model) not in seen for seed in seeds for model in grouped):
        raise ValueError('each seed must have all three models')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="380" viewBox="0 0 720 380">',
           '<rect width="720" height="380" fill="white"/>',
           f'<text x="30" y="34" font-family="sans-serif" font-size="20">GTSRB: CA and ASR mean ({len(seeds)} seeds)</text>',
           '<text x="30" y="59" font-family="sans-serif" font-size="13">Percent; baseline 0, scale 0–100</text>']
    for i, model in enumerate(('clean', 'attack', 'defense')):
        y = 102 + i * 82
        svg.append(f'<text x="28" y="{y+18}" font-family="sans-serif" font-size="15">{escape(model.title())}</text>')
        for offset, metric, color in ((0, 'ca', '#2563eb'), (27, 'asr', '#ea580c')):
            value = mean(grouped[model][metric]) * 100
            svg.append(f'<rect x="130" y="{y+offset}" width="{value*4:.2f}" height="22" fill="{color}"/>')
            svg.append(f'<text x="{140+value*4:.2f}" y="{y+offset+16}" font-family="sans-serif" font-size="13">{value:.2f}%</text>')
    svg.append('<text x="130" y="355" fill="#2563eb" font-family="sans-serif" font-size="14">CA</text>')
    svg.append('<text x="215" y="355" fill="#ea580c" font-family="sans-serif" font-size="14">ASR</text></svg>')
    return '\n'.join(svg) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('csv_file', type=Path)
    parser.add_argument('svg_file', type=Path)
    args = parser.parse_args()
    with args.csv_file.open(newline='', encoding='utf-8') as f:
        output = render(csv.DictReader(f))
    args.svg_file.write_text(output, encoding='utf-8')


if __name__ == '__main__':
    main()
