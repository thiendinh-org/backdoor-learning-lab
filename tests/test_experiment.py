import unittest
from pathlib import Path
from PIL import Image
import torch
from src.experiment import CNN, Images, accuracy, split_tracks, audit_split, dataset_manifest


class FakeData:
    def __getitem__(self, index):
        return Image.new('RGB', (32, 32), 'black'), index % 2


class ConstantModel(torch.nn.Module):
    def forward(self, x):
        result = torch.zeros((len(x), 43))
        result[:, 0] = 1
        return result


class ExperimentTests(unittest.TestCase):
    def test_track_groups_are_disjoint(self):
        samples = [(Path(f'{label:05d}/{track:05d}_{frame:05d}.ppm'), label)
                   for label in range(2) for track in range(10) for frame in range(3)]
        splits = split_tracks(samples, 42, .2, .1)
        self.assertEqual(set().union(*map(set, splits.values())), set(range(len(samples))))
        tracks = [{(samples[i][1], samples[i][0].name.split('_')[0]) for i in split} for split in splits.values()]
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(tracks[i] & tracks[j])
        self.assertEqual(splits, split_tracks(samples, 42, .2, .1))

    def test_split_audit_rejects_track_leakage_and_target_poison(self):
        samples = [(Path(f'{label:05d}/{track:05d}_{frame:05d}.ppm'), label)
                   for label in range(2) for track in range(10) for frame in range(3)]
        splits = split_tracks(samples, 42, .2, .1)
        candidate = next(i for i in splits['train'] if samples[i][1] == 1)
        audit_split(samples, splits, [candidate], 0)
        target = next(i for i in splits['train'] if samples[i][1] == 0)
        with self.assertRaisesRegex(ValueError, 'outside the target'):
            audit_split(samples, splits, [target], 0)
        leaking = {k: list(v) for k, v in splits.items()}
        leaking['train'].remove(candidate)
        leaking['validation'].append(candidate)
        with self.assertRaisesRegex(ValueError, 'track crosses'):
            audit_split(samples, leaking, [], 0)

    def test_manifest_is_path_portable_and_sensitive_to_order(self):
        class Samples:
            _samples = [('/tmp/data/00001/00002_00003.ppm', 1),
                        ('/tmp/data/00001/00002_00004.ppm', 1)]
        first = dataset_manifest(Samples())
        Samples._samples = [(path.replace('/tmp/data', '/other'), label)
                            for path, label in Samples._samples]
        self.assertEqual(first['sha256'], dataset_manifest(Samples())['sha256'])
        Samples._samples.reverse()
        self.assertNotEqual(first['sha256'], dataset_manifest(Samples())['sha256'])

    def test_poison_changes_only_selected_label_and_patch(self):
        cfg = {'patch_size': 3, 'target': 7}
        data = Images(FakeData(), [0, 1], cfg, poison_indices=[1])
        clean, clean_label = data[0]
        poison, poison_label = data[1]
        self.assertEqual((clean_label, poison_label), (0, 7))
        self.assertEqual(float(clean.sum()), 0)
        self.assertEqual(float(poison.sum()), 27)
        self.assertEqual(float(poison[:, :-3, :].sum()), 0)

    def test_targeted_asr_uses_target_predictions(self):
        model = ConstantModel()
        loader = [(torch.zeros(3, 3, 32, 32), torch.tensor([1, 2, 3]))]
        self.assertEqual(accuracy(model, loader, 'cpu', target=0), {'value': 1.0, 'numerator': 3, 'denominator': 3})
        self.assertEqual(accuracy(model, loader, 'cpu')['value'], 0)

    def test_cnn_shape(self):
        self.assertEqual(tuple(CNN()(torch.zeros(2, 3, 32, 32)).shape), (2, 43))


if __name__ == '__main__':
    unittest.main()
