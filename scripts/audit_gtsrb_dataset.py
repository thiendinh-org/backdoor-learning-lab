"""Audit GTSRB labels, loader and five examples without model training."""
import argparse
import collections
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from src.experiment import loaders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/default.json'))
    parser.add_argument('--output', type=Path, default=Path('outputs/gtsrb-audit'))
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf8'))
    cfg['download'] = args.download
    ds, splits, poison, train_manifest, test_manifest = loaders(cfg)
    for name, manifest in [('train', train_manifest), ('test', test_manifest)]:
        labels = [int(x['label']) for x in manifest['samples']]
        if set(labels) != set(range(43)):
            raise ValueError(f'{name} must contain all 43 labels 0..42')
    batch, labels = next(iter(ds['clean']))
    if batch.ndim != 4 or tuple(batch.shape[1:]) != (3, 32, 32) or batch.dtype != torch.float32:
        raise ValueError('unexpected batch shape or dtype')
    if not torch.isfinite(batch).all() or batch.min() < 0 or batch.max() > 1:
        raise ValueError('unexpected image tensor values')
    if labels.dtype != torch.int64 or labels.min() < 0 or labels.max() > 42:
        raise ValueError('unexpected batch labels')
    # Pull deterministic ordered indices directly rather than shuffled loader.
    dataset = ds['clean'].dataset
    if len(dataset) < 5:
        raise ValueError('need five training samples')
    canvas = Image.new('RGB', (5 * 128, 154), 'white')
    draw = ImageDraw.Draw(canvas)
    samples = []
    selected = []
    seen_labels = set()
    for i, original_index in enumerate(dataset.indices):
        label = int(dataset.base._samples[original_index][1])
        if label not in seen_labels:
            selected.append(i)
            seen_labels.add(label)
            if len(selected) == 5:
                break
    if len(selected) != 5:
        raise ValueError('need five distinct labels for sample illustration')
    for position, i in enumerate(selected):
        tensor, label = dataset[i]
        image = Image.fromarray((tensor.permute(1, 2, 0).mul(255).round().byte().numpy())).resize((128, 128))
        canvas.paste(image, (128 * position, 0))
        draw.text((128 * position + 4, 132), f'label {int(label)}', fill='black')
        samples.append({'dataset_index': i, 'label': int(label)})
    counts = {name: dict(sorted(collections.Counter(int(x['label']) for x in manifest['samples']).items()))
              for name, manifest in [('train', train_manifest), ('test', test_manifest)]}
    report = {'seed': cfg['seed'], 'batch_shape': list(batch.shape), 'batch_dtype': str(batch.dtype),
              'split_sizes': {k: len(v) for k, v in splits.items()}, 'poison_count': len(poison),
              'manifest_sha256': {'train': train_manifest['sha256'], 'test': test_manifest['sha256']},
              'counts_by_class': counts, 'samples': samples}
    args.output.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output / 'five-samples.png')
    (args.output / 'dataset-audit.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report, indent=2))
    print('PASS: GTSRB labels, RGB tensor batch and five sample images')


if __name__ == '__main__':
    main()
