"""Exercise the real fine-tuning pipeline on a tiny synthetic image dataset."""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from src import experiment


class SyntheticGTSRB:
    def __init__(self, root, split, training_active):
        self.split = split
        self.training_active = training_active
        if split == 'train':
            self._samples = [(root / 'train' / f'{label:05d}' / f'{track:05d}_00000.ppm', label)
                             for label in range(2) for track in range(5)]
        else:
            self._samples = [(root / 'test' / f'{index:05d}.ppm', index % 2) for index in range(4)]

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, index):
        if self.split == 'test' and self.training_active():
            raise AssertionError('test image accessed during training or validation')
        label = self._samples[index][1]
        return Image.new('RGB', (32, 32), ('black', 'white')[label]), label


class FineTuningPipelineTests(unittest.TestCase):
    def test_defense_loads_attack_uses_clean_subset_and_roundtrips(self):
        real_train, real_load = experiment.train, torch.load
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        training = False
        calls = []
        optimizer_classes, loss_classes = [], []

        class RecordedAdam(torch.optim.Adam):
            def __init__(self, *args, **kwargs):
                optimizer_classes.append(type(self).__name__)
                super().__init__(*args, **kwargs)

        class RecordedCrossEntropy(torch.nn.CrossEntropyLoss):
            def __init__(self, *args, **kwargs):
                loss_classes.append(type(self).__name__)
                super().__init__(*args, **kwargs)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            datasets = {name: SyntheticGTSRB(root, name, lambda: training) for name in ('train', 'test')}
            config = {'data_dir': str(root / 'data'), 'seed': 42, 'validation_fraction': .2,
                      'defense_fraction': .2, 'poison_fraction': .5, 'target': 0, 'patch_size': 4,
                      'batch_size': 2, 'epochs': 1, 'lr': .001, 'defense_epochs': 1, 'defense_lr': .0001}
            config_path = root / 'config.json'
            config_path.write_text(json.dumps(config), encoding='utf8')
            output = root / 'outputs'

            def train_and_check(model, loader, validation, cfg, device, epochs, lr, patience=None):
                nonlocal training
                phase = ('clean', 'attack', 'defense')[len(calls)]
                self.assertIs(loader.dataset.base, datasets['train'])
                self.assertIs(validation.dataset.base, datasets['train'])
                initial = {key: value.detach().clone() for key, value in model.state_dict().items()}
                generator_state = loader.generator.get_state().clone()
                run_dir = next(output.iterdir())
                saved_splits = json.loads((run_dir / 'splits.json').read_text(encoding='utf8'))
                self.assertEqual(validation.dataset.indices, saved_splits['splits']['validation'])
                self.assertFalse(validation.dataset.poison_indices)
                if phase in ('clean', 'attack'):
                    self.assertIsInstance(model, experiment.CNN)
                    self.assertEqual(loader.dataset.indices, saved_splits['splits']['train'])
                    self.assertEqual(loader.batch_size, config['batch_size'])
                    self.assertEqual((epochs, lr, str(device), patience),
                                     (config['epochs'], config['lr'], 'cpu', None))
                    if phase == 'clean':
                        self.assertFalse(loader.dataset.poison_indices)
                    else:
                        self.assertEqual(loader.dataset.poison_indices, set(saved_splits['poison_indices']))
                        self.assertTrue(loader.dataset.poison_indices)
                        for key in initial:
                            torch.testing.assert_close(initial[key], calls[0]['initial'][key], rtol=0, atol=0)
                        self.assertTrue(any(not torch.equal(initial[key], calls[0]['final'][key])
                                            for key in initial), 'attack must not warm-start from clean weights')
                        self.assertTrue(torch.equal(generator_state, calls[0]['generator_state']))
                        self.assertIs(validation, calls[0]['validation_loader'])
                if phase == 'defense':
                    saved_attack = real_load(run_dir / 'attack.pt', map_location='cpu', weights_only=True)
                    for key in initial:
                        torch.testing.assert_close(initial[key], saved_attack[key], rtol=0, atol=0)
                    splits = saved_splits['splits']
                    self.assertEqual(loader.dataset.indices, splits['defense'])
                    self.assertEqual(loader.dataset.mode, 'clean')
                    self.assertFalse(loader.dataset.poison_indices)
                    self.assertFalse(set(splits['defense']) & set(splits['train']))
                    self.assertFalse(set(splits['defense']) & set(splits['validation']))
                    self.assertEqual((epochs, lr), (config['defense_epochs'], config['defense_lr']))
                training = True
                try:
                    history = real_train(model, loader, validation, cfg, device, epochs, lr, patience=patience)
                finally:
                    training = False
                final = {key: value.detach().clone() for key, value in model.state_dict().items()}
                calls.append({'phase': phase, 'initial': initial, 'final': final,
                              'generator_state': generator_state, 'validation_loader': validation})
                return history

            arguments = ['experiment', '--config', str(config_path), '--output', str(output)]
            with patch('sys.argv', arguments), \
                    patch.object(experiment, 'GTSRB', side_effect=lambda root, split, download: datasets[split]), \
                    patch.object(torch.cuda, 'is_available', return_value=False), \
                    patch.object(experiment, 'OPTIMIZER_CLASS', RecordedAdam), \
                    patch.object(experiment, 'LOSS_CLASS', RecordedCrossEntropy), \
                    patch.object(torch, 'load', wraps=real_load) as load_checkpoint, \
                    patch.object(experiment, 'train', side_effect=train_and_check), \
                    contextlib.redirect_stdout(io.StringIO()):
                experiment.main()

            self.assertEqual([call['phase'] for call in calls], ['clean', 'attack', 'defense'])
            attack_loads = [call for call in load_checkpoint.call_args_list if Path(call.args[0]).name == 'attack.pt']
            self.assertTrue(attack_loads, 'defense must read its saved parent checkpoint')
            self.assertTrue(all(call.kwargs.get('weights_only') is True for call in attack_loads))
            attack = calls[1]
            self.assertTrue(any(not torch.equal(attack['initial'][key], attack['final'][key])
                                for key in attack['initial']), 'attack training must update parameters')
            defense = calls[-1]
            self.assertTrue(any(not torch.equal(defense['initial'][key], defense['final'][key])
                                for key in defense['initial']), 'fine-tuning must update parameters')
            run_dir = next(output.iterdir())
            metadata = json.loads((run_dir / 'metadata.json').read_text(encoding='utf8'))
            self.assertEqual(metadata['run_id'], run_dir.name)
            self.assertEqual(optimizer_classes, [metadata['optimizer']] * 3)
            self.assertEqual(loss_classes, [metadata['loss_function']] * 3)
            for key, value in config.items():
                self.assertEqual(metadata['config'][key], value)
            restored_attack = experiment.CNN().cpu().eval()
            restored_attack.load_state_dict(real_load(run_dir / 'attack.pt', map_location='cpu', weights_only=True),
                                            strict=True)
            for key, value in restored_attack.state_dict().items():
                torch.testing.assert_close(value, attack['final'][key], rtol=0, atol=0)
            with torch.inference_mode():
                attack_logits = restored_attack(torch.zeros(2, 3, 32, 32))
            self.assertEqual(tuple(attack_logits.shape), (2, 43))
            self.assertTrue(torch.isfinite(attack_logits).all())
            history = json.loads((run_dir / 'defense-history.json').read_text(encoding='utf8'))
            self.assertEqual(len(history), config['defense_epochs'])
            self.assertTrue(all(math.isfinite(row['loss']) and math.isfinite(row['validation_ca']) for row in history))
            restored = experiment.CNN().cpu().eval()
            restored.load_state_dict(real_load(run_dir / 'defense.pt', map_location='cpu', weights_only=True), strict=True)
            for key, value in restored.state_dict().items():
                torch.testing.assert_close(value, defense['final'][key], rtol=0, atol=0)
            with torch.inference_mode():
                logits = restored(torch.zeros(2, 3, 32, 32))
            self.assertEqual(tuple(logits.shape), (2, 43))
            self.assertTrue(torch.isfinite(logits).all())


if __name__ == '__main__':
    unittest.main()

