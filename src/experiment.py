"""Reproducible educational GTSRB clean, BadNets, and fine-tuning pipeline."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import GTSRB
from torchvision.transforms import functional as TF


OPTIMIZER_CLASS = torch.optim.Adam
LOSS_CLASS = nn.CrossEntropyLoss


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Linear(128, 43)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def split_tracks(samples, seed, validation_fraction, defense_fraction):
    """Keep frames from the same class and track together in one split."""
    groups = defaultdict(lambda: defaultdict(list))
    for i, (path, label) in enumerate(samples):
        track = Path(path).name.split('_')[0]
        groups[int(label)][track].append(i)
    rng = random.Random(seed)
    result = {'train': [], 'validation': [], 'defense': []}
    for label, tracks in sorted(groups.items()):
        keys = sorted(tracks)
        rng.shuffle(keys)
        if len(keys) < 3:
            raise ValueError(f'class {label} has fewer than 3 tracks; cannot split without leakage')
        nv = max(1, round(len(keys) * validation_fraction))
        nd = max(1, round(len(keys) * defense_fraction))
        if nv + nd >= len(keys):
            raise ValueError(f'fractions leave no training track for class {label}')
        for name, selected in [('validation', keys[:nv]), ('defense', keys[nv:nv+nd]), ('train', keys[nv+nd:])]:
            for key in selected:
                result[name].extend(tracks[key])
    return result


class Images(Dataset):
    def __init__(self, base, indices, cfg, mode='clean', poison_indices=()):
        self.base, self.indices, self.cfg, self.mode = base, list(indices), cfg, mode
        self.poison_indices = set(poison_indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original_index = self.indices[index]
        image, label = self.base[original_index]
        x = TF.to_tensor(TF.resize(image.convert('RGB'), [32, 32]))
        if self.mode == 'triggered' or original_index in self.poison_indices:
            size = self.cfg['patch_size']
            x[:, -size:, -size:] = 1.0
            if self.mode != 'triggered':
                label = self.cfg['target']
        return x, label


def dataset_manifest(base):
    """Use relative class/filename and label, excluding machine-specific paths."""
    samples = [{'path': '/'.join(Path(path).parts[-2:]), 'label': int(label)}
               for path, label in base._samples]
    data = json.dumps(samples, sort_keys=True, separators=(',', ':')).encode('utf8')
    return {'sha256': hashlib.sha256(data).hexdigest(), 'samples': samples}


def audit_split(samples, splits, poison, target):
    """Reject overlapping indices/tracks, target samples in poison, and omitted rows."""
    indices = [i for name in ('train', 'validation', 'defense') for i in splits[name]]
    if sorted(indices) != list(range(len(samples))):
        raise ValueError('split indices must partition the training dataset exactly once')
    tracks = {}
    for name, members in splits.items():
        for i in members:
            path, label = samples[i]
            key = (int(label), Path(path).name.split('_')[0])
            if key in tracks and tracks[key] != name:
                raise ValueError(f'track crosses splits: {key}')
            tracks[key] = name
    if len(poison) != len(set(poison)) or not set(poison).issubset(splits['train']):
        raise ValueError('poison indices must be unique members of train')
    if any(int(samples[i][1]) == target for i in poison):
        raise ValueError('poison inputs must originate outside the target class')


def loaders(cfg):
    base = GTSRB(cfg['data_dir'], split='train', download=cfg['download'])
    test = GTSRB(cfg['data_dir'], split='test', download=cfg['download'])
    splits = split_tracks(base._samples, cfg['seed'], cfg['validation_fraction'], cfg['defense_fraction'])
    candidates = [i for i in splits['train'] if int(base._samples[i][1]) != cfg['target']]
    count = min(len(candidates), round(cfg['poison_fraction'] * len(splits['train'])))
    poison = random.Random(cfg['seed']).sample(candidates, count)
    audit_split(base._samples, splits, poison, cfg['target'])
    non_target = [i for i, (_, label) in enumerate(test._samples) if int(label) != cfg['target']]
    datasets = {'clean': Images(base, splits['train'], cfg), 'attack': Images(base, splits['train'], cfg, poison_indices=poison),
                'defense': Images(base, splits['defense'], cfg), 'validation': Images(base, splits['validation'], cfg),
                'test': Images(test, range(len(test)), cfg), 'triggered': Images(test, non_target, cfg, mode='triggered')}
    result = {}
    for name, dataset in datasets.items():
        gen = torch.Generator().manual_seed(cfg['seed'])
        result[name] = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=name in ('clean', 'attack', 'defense'), num_workers=0, generator=gen)
    return result, splits, poison, dataset_manifest(base), dataset_manifest(test)


def accuracy(model, loader, device, target=None):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            prediction = model(x.to(device)).argmax(1).cpu()
            correct += int((prediction == (y if target is None else target)).sum())
            total += len(y)
    if not total:
        raise ValueError('empty evaluation set')
    return {'value': correct / total, 'numerator': correct, 'denominator': total}


def train(model, loader, validation, cfg, device, epochs, lr, patience=None):
    # Disabled by default so historical runs retain their original behavior.
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError('patience must be a positive integer or None')
    optimizer = OPTIMIZER_CLASS(model.parameters(), lr=lr)
    criterion = LOSS_CLASS()
    best, best_state, history = -1.0, None, []
    stale_epochs = 0
    for epoch in range(epochs):
        model.train()
        loss_sum = count = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            count += len(y)
        score = accuracy(model, validation, device)['value']
        history.append({'epoch': epoch + 1, 'loss': loss_sum / count, 'validation_ca': score})
        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if patience is not None and stale_epochs >= patience:
                break
    model.load_state_dict(best_state)
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.json')
    parser.add_argument('--data-dir')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--output', default='outputs')
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf8'))
    cfg['data_dir'] = args.data_dir or cfg['data_dir']
    cfg['download'] = args.download
    if args.seed is not None:
        cfg['seed'] = args.seed
    assert 0 <= cfg['target'] < 43 and 1 <= cfg['patch_size'] <= 32
    assert 0 <= cfg['poison_fraction'] <= 1 and 0 < cfg['validation_fraction'] < 1 and 0 < cfg['defense_fraction'] < 1
    assert cfg['epochs'] > 0 and cfg['defense_epochs'] > 0 and cfg['batch_size'] > 0
    patience = cfg.get('defense_patience')
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError('defense_patience must be a positive integer or null')
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg['seed'])
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    ds, splits, poison, train_manifest, test_manifest = loaders(cfg)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + f"-seed{cfg['seed']}"
    out = Path(args.output) / run_id
    out.mkdir(parents=True, exist_ok=False)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    metadata = {'run_id': run_id, 'config': cfg, 'git_commit': commit, 'python': platform.python_version(),
                'torch': torch.__version__, 'device': str(device),
                'optimizer': OPTIMIZER_CLASS.__name__, 'loss_function': LOSS_CLASS.__name__,
                'split_sizes': {k: len(v) for k, v in splits.items()},
                'poison_count': len(poison), 'test_count': len(ds['test'].dataset), 'non_target_test_count': len(ds['triggered'].dataset)}
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    (out / 'dataset-manifests.json').write_text(json.dumps({'train': train_manifest, 'test': test_manifest}), encoding='utf8')
    (out / 'splits.json').write_text(json.dumps({'splits': splits, 'poison_indices': poison}), encoding='utf8')
    results = []
    for name in ('clean', 'attack', 'defense'):
        if name == 'defense':
            model.load_state_dict(torch.load(out / 'attack.pt', map_location=device, weights_only=True))
        else:
            torch.manual_seed(cfg['seed'])
            model = CNN().to(device)
        history = train(model, ds[name], ds['validation'], cfg, device,
                        cfg['defense_epochs'] if name == 'defense' else cfg['epochs'],
                        cfg['defense_lr'] if name == 'defense' else cfg['lr'],
                        patience=cfg.get('defense_patience') if name == 'defense' else None)
        torch.save(model.state_dict(), out / f'{name}.pt')
        (out / f'{name}-history.json').write_text(json.dumps(history, indent=2), encoding='utf8')
        ca = accuracy(model, ds['test'], device)
        asr = accuracy(model, ds['triggered'], device, cfg['target'])
        results.append({'model': name, 'ca': ca['value'], 'ca_correct': ca['numerator'], 'ca_n': ca['denominator'],
                        'asr': asr['value'], 'asr_success': asr['numerator'], 'asr_n': asr['denominator']})
    with (out / 'metrics.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys()); writer.writeheader(); writer.writerows(results)
    print(json.dumps({'run_id': run_id, 'output': str(out), 'results': results}, indent=2))


if __name__ == '__main__':
    main()
