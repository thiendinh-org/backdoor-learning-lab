"""Extract and validate metrics from GitHub Actions artifact ZIPs."""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile


def extract(paths):
    rows = []
    seen = set()
    reference = None
    for path in paths:
        with ZipFile(path) as z:
            metadata_files = [n for n in z.namelist() if n.endswith('/metadata.json')]
            if len(metadata_files) != 1:
                raise ValueError(f'{path}: expected one metadata file')
            directory = metadata_files[0].rsplit('/', 1)[0]
            meta = json.loads(z.read(metadata_files[0]))
            config = {k: v for k, v in meta['config'].items() if k not in ('seed', 'data_dir', 'download')}
            fingerprint = (meta['git_commit'], config)
            if reference is None:
                reference = fingerprint
            elif fingerprint != reference:
                raise ValueError(f'{path}: commit or configuration mismatch')
            if meta['run_id'] in seen:
                raise ValueError(f'{path}: duplicate run ID')
            seen.add(meta['run_id'])
            metrics = list(csv.DictReader(io.StringIO(z.read(directory + '/metrics.csv').decode('utf-8'))))
            if len(metrics) != 3 or {r['model'] for r in metrics} != {'clean', 'attack', 'defense'}:
                raise ValueError(f'{path}: incomplete models')
            for row in metrics:
                for metric, numerator, denominator in [('ca', 'ca_correct', 'ca_n'), ('asr', 'asr_success', 'asr_n')]:
                    n, d = int(row[numerator]), int(row[denominator])
                    if d <= 0 or n < 0 or n > d or abs(float(row[metric]) - n / d) > 1e-12:
                        raise ValueError(f'{path}: inconsistent {metric}')
                rows.append({'seed': meta['config']['seed'], 'run_id': meta['run_id'], **row})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('artifacts', nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    rows = extract(args.artifacts)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
