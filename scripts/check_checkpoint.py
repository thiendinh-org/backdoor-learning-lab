"""Load a saved experiment checkpoint and run a finite CPU inference batch."""
import argparse
import json
from pathlib import Path
import torch
from src.experiment import CNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--model', choices=('clean', 'attack', 'defense'), default='attack')
    args = parser.parse_args()
    metadata = json.loads((args.run_dir / 'metadata.json').read_text())
    torch.manual_seed(metadata['config']['seed'])
    model = CNN().cpu()
    checkpoint = args.run_dir / f'{args.model}.pt'
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(weights, strict=True)
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError('checkpoint contains non-finite parameters')
    model.eval()
    with torch.no_grad():
        logits = model(torch.rand(4, 3, 32, 32))
    if logits.shape != (4, 43) or not torch.isfinite(logits).all():
        raise ValueError('invalid or non-finite output logits')
    print(json.dumps({'run_id': metadata['run_id'], 'commit': metadata['git_commit'],
                      'model': args.model, 'checkpoint': str(checkpoint), 'input': [4,3,32,32],
                      'output': list(logits.shape), 'finite': True}))


if __name__ == '__main__':
    main()

