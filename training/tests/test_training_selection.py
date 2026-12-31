import math
import unittest

import torch

from train import evaluate_token_loss


class ConstantLogitModel(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.calls = 0

    def forward(self, values):
        self.calls += 1
        return torch.zeros((*values.shape, self.vocab_size), dtype=torch.float32, device=values.device)


class TrainingSelectionTests(unittest.TestCase):
    def test_full_validation_visits_every_document_deterministically(self):
        model = ConstantLogitModel(vocab_size=4)
        model.train()
        docs = [
            [0, 1, 2, 3, 0],
            [1, 2, 3, 0, 1, 2],
        ]
        loss, token_count = evaluate_token_loss(
            model, docs, context=2, device=torch.device("cpu"), vocab_size=4
        )
        self.assertAlmostEqual(loss, math.log(4), places=6)
        self.assertEqual(token_count, 9)
        self.assertEqual(model.calls, 5)
        self.assertTrue(model.training)

    def test_validation_is_independent_of_rng_state(self):
        model = ConstantLogitModel(vocab_size=4)
        docs = [[0, 1, 2, 3], [3, 2, 1, 0]]
        torch.manual_seed(1)
        first = evaluate_token_loss(model, docs, 2, torch.device("cpu"), 4)
        torch.manual_seed(999)
        second = evaluate_token_loss(model, docs, 2, torch.device("cpu"), 4)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
