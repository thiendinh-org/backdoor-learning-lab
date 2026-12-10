"""Behavioral tests for optional defense early stopping."""
import unittest
from unittest.mock import patch

import torch

from src.experiment import train


class EarlyStoppingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = torch.nn.Linear(1, 2)
        self.loader = [(torch.tensor([[1.0], [2.0]]), torch.tensor([0, 1]))]

    def test_patience_stops_and_restores_best_validation_checkpoint(self):
        scores = iter([0.4, 0.6, 0.5, 0.5, 0.9])
        states = []

        def validate(model, loader, device):
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            return {'value': next(scores)}

        with patch('src.experiment.accuracy', side_effect=validate):
            history = train(self.model, self.loader, [], {}, 'cpu', 5, 0.01, patience=2)
        self.assertEqual([x['epoch'] for x in history], [1, 2, 3, 4])
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, states[1][key])
        self.assertTrue(any(not torch.equal(states[1][key], states[-1][key]) for key in states[1]))

    def test_default_runs_all_epochs_and_ties_preserve_first_best(self):
        states = []

        def validate(model, loader, device):
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            return {'value': 0.5}

        with patch('src.experiment.accuracy', side_effect=validate):
            history = train(self.model, self.loader, [], {}, 'cpu', 4, 0.01)
        self.assertEqual(len(history), 4)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, states[0][key])

    def test_rejects_invalid_patience_before_training(self):
        for value in (0, -1, True, 1.5, '2'):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'positive integer'):
                    train(self.model, self.loader, [], {}, 'cpu', 2, 0.01, patience=value)


if __name__ == '__main__':
    unittest.main()
