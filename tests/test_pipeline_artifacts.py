"""Check synthetic pipeline outputs across the existing analysis tools."""
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from scripts.aggregate import aggregate
from scripts.extract_metrics import extract
from scripts.plot_metrics import render
from src import experiment
from test_fine_tuning_pipeline import SyntheticGTSRB


class PipelineArtifactTests(unittest.TestCase):
    def test_two_seed_outputs_feed_extraction_summary_and_chart(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {'data_dir': str(root / 'data'), 'seed': 42, 'validation_fraction': .2,
                      'defense_fraction': .2, 'poison_fraction': .5, 'target': 0, 'patch_size': 4,
                      'batch_size': 2, 'epochs': 1, 'lr': .001, 'defense_epochs': 1, 'defense_lr': .0001}
            config_file = root / 'config.json'
            config_file.write_text(json.dumps(config), encoding='utf8')
            output = root / 'outputs'
            for seed in (42, 123):
                arguments = ['experiment', '--config', str(config_file), '--output', str(output), '--seed', str(seed)]
                with patch('sys.argv', arguments), \
                        patch.object(experiment, 'GTSRB', side_effect=lambda root, split, download:
                                     SyntheticGTSRB(Path(root), split, lambda: False)), \
                        patch.object(torch.cuda, 'is_available', return_value=False), \
                        patch.object(experiment.subprocess, 'check_output', return_value='a' * 40), \
                        contextlib.redirect_stdout(io.StringIO()):
                    experiment.main()

            runs = sorted(output.iterdir())
            self.assertEqual(len(runs), 2)
            originals = {file: file.read_bytes() for run in runs for file in run.iterdir()}
            archives, measured = [], {}
            for run in runs:
                metadata = json.loads((run / 'metadata.json').read_text(encoding='utf8'))
                with (run / 'metrics.csv').open(encoding='utf8', newline='') as handle:
                    for row in csv.DictReader(handle):
                        measured[(run.name, row['model'])] = (metadata, row, run)
                archive = root / f'{run.name}.zip'
                with ZipFile(archive, 'w', ZIP_DEFLATED) as bundle:
                    for file in sorted(run.iterdir()):
                        bundle.write(file, f'{run.name}/{file.name}')
                archives.append(archive)

            rows = extract(archives, verify_checkpoints=True)
            self.assertEqual(len(rows), 6)
            self.assertEqual({row['seed'] for row in rows}, {42, 123})
            for row in rows:
                metadata, recorded, run = measured[(row['run_id'], row['model'])]
                self.assertEqual(row['commit'], metadata['git_commit'])
                self.assertEqual(row['seed'], metadata['config']['seed'])
                for field in ('ca', 'ca_correct', 'ca_n', 'asr', 'asr_success', 'asr_n'):
                    self.assertEqual(row[field], recorded[field])
                checkpoint = run / f"{row['model']}.pt"
                self.assertEqual(row['checkpoint'], f'{run.name}/{checkpoint.name}')
                self.assertEqual(row['checkpoint_sha256'], hashlib.sha256(checkpoint.read_bytes()).hexdigest())

            summary = aggregate(runs)
            for model in ('clean', 'attack', 'defense'):
                for metric in ('CA', 'ASR'):
                    self.assertIn(f'| {model} | {metric} | 2 |', summary)
            for row in rows:
                self.assertIn(f"| {row['run_id']} | {row['seed']} | {row['model']} | "
                              f"{float(row['ca']):.4f} | {float(row['asr']):.4f} |", summary)

            csv_file = root / 'extracted.csv'
            with csv_file.open('w', encoding='utf8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with csv_file.open(encoding='utf8', newline='') as handle:
                svg = render(csv.DictReader(handle))
            tree = ElementTree.fromstring(svg)
            self.assertEqual(tree.tag, '{http://www.w3.org/2000/svg}svg')
            self.assertIn('(2 seeds)', svg)
            for model in ('clean', 'attack', 'defense'):
                self.assertIn(model.title(), svg)
                for metric in ('ca', 'asr'):
                    expected = mean(float(row[metric]) for row in rows if row['model'] == model) * 100
                    self.assertIn(f'{expected:.2f}%', svg)
            self.assertEqual({file: file.read_bytes() for file in originals}, originals)


if __name__ == '__main__':
    unittest.main()
