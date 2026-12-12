import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch

from src.experiment import Images, loaders


class FakeGTSRB:
    def __init__(self, root, split, download):
        self._samples = [
            (Path(f"{label:05d}/{track:05d}_{frame:05d}.ppm"), label)
            for label in range(2) for track in range(10) for frame in range(3)
        ]
        self.images = [Image.new("RGB", (32, 32), (10, 20, 30))
                       for _ in self._samples]

    def __getitem__(self, index):
        return self.images[index], self._samples[index][1]

    def __len__(self):
        return len(self._samples)


class PoisonProtocolTests(unittest.TestCase):
    def config(self, seed=42):
        return {"data_dir": "unused", "download": False, "seed": seed,
                "validation_fraction": .2, "defense_fraction": .1,
                "poison_fraction": .1, "target": 0, "patch_size": 4,
                "batch_size": 8}

    def test_selection_is_seeded_unique_train_non_target_and_ratio(self):
        with patch("src.experiment.GTSRB", FakeGTSRB):
            _, splits, poison, _, _ = loaders(self.config())
            _, same_splits, same_poison, _, _ = loaders(self.config())
            _, _, different_poison, _, _ = loaders(self.config(123))
        self.assertEqual((splits, poison), (same_splits, same_poison))
        self.assertNotEqual(poison, different_poison)
        self.assertEqual(len(poison), round(.1 * len(splits["train"])))
        self.assertEqual(len(poison), len(set(poison)))
        self.assertTrue(set(poison) <= set(splits["train"]))
        base = FakeGTSRB(None, "train", False)
        self.assertTrue(all(base._samples[i][1] != 0 for i in poison))

    def test_patch_is_exact_4x4_rgb_and_clean_data_are_unchanged(self):
        base = FakeGTSRB(None, "train", False)
        index = 30  # first non-target sample
        cfg = self.config()
        clean = Images(base, [index], cfg)
        attacked = Images(base, [index], cfg, poison_indices=[index])
        for size in ((32, 32), (17, 29), (61, 47)):
            with self.subTest(source_size=size):
                base.images[index] = Image.new("RGB", size, (10, 20, 30))
                base.images[index].putpixel((0, 0), (80, 100, 120))
                original_bytes = base.images[index].tobytes()
                before, original_label = clean[0]
                altered, attack_label = attacked[0]
                after, after_label = clean[0]
                self.assertEqual(tuple(altered.shape), (3, 32, 32))
                self.assertEqual(altered.dtype, torch.float32)
                self.assertEqual((original_label, attack_label, after_label), (1, 0, 1))
                self.assertTrue(torch.equal(before, after))
                self.assertEqual(base.images[index].tobytes(), original_bytes)
                self.assertTrue(torch.equal(altered[:, -4:, -4:], torch.ones(3, 4, 4)))
                expected_changes = torch.zeros((32, 32), dtype=torch.bool)
                expected_changes[-4:, -4:] = True
                self.assertTrue(torch.equal((before != altered).any(dim=0), expected_changes))

    def test_attack_and_triggered_views_preserve_all_clean_views(self):
        cfg = self.config()
        with patch("src.experiment.GTSRB", FakeGTSRB):
            datasets, _, poison, _, _ = loaders(cfg)
        clean_names = ("clean", "validation", "defense", "test")
        before = {name: list(datasets[name].dataset) for name in clean_names}
        bases = {id(loader.dataset.base): loader.dataset.base
                 for loader in datasets.values()}
        original_bytes = {key: [image.tobytes() for image in base.images]
                          for key, base in bases.items()}
        attack = datasets["attack"].dataset
        for position, original_index in enumerate(attack.indices):
            image, label = attack[position]
            clean_image, clean_label = before["clean"][position]
            if original_index in poison:
                self.assertNotEqual(clean_label, cfg["target"])
                self.assertEqual(label, cfg["target"])
                self.assertTrue(torch.equal(image[:, -4:, -4:], torch.ones(3, 4, 4)))
            else:
                self.assertEqual(label, clean_label)
                self.assertTrue(torch.equal(image, clean_image))
        for _ in datasets["triggered"].dataset:
            pass
        for name in clean_names:
            self.assertEqual(len(datasets[name].dataset), len(before[name]), name)
            for saved, current in zip(before[name], datasets[name].dataset):
                self.assertEqual(current[1], saved[1], name)
                self.assertTrue(torch.equal(current[0], saved[0]), name)
        for key, base in bases.items():
            self.assertEqual([image.tobytes() for image in base.images], original_bytes[key])

    def test_test_mode_retains_original_label_and_does_not_mutate_base(self):
        base = FakeGTSRB(None, "test", False)
        before = base.images[30].tobytes()
        image, label = Images(base, [30], self.config(), mode="triggered")[0]
        self.assertEqual(label, 1)
        self.assertTrue(torch.equal(image[:, -4:, -4:], torch.ones(3, 4, 4)))
        self.assertEqual(base.images[30].tobytes(), before)


if __name__ == "__main__":
    unittest.main()
