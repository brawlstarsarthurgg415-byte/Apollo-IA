import unittest
import json
import torch
import torch.nn.functional as F

from apollo.model import ApolloConfig, ApolloLM
from apollo.quantization import compare_fp32_int8


class QuantizationTests(unittest.TestCase):
    def test_int8_comparison_reports_memory_speed_and_quality(self):
        torch.manual_seed(3)
        model = ApolloLM(ApolloConfig(vocab_size=270, context=8, width=16, layers=1, heads=2, dropout=0.0))
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        seed_batch = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11]], dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        train_loss = F.cross_entropy(
            model(seed_batch[:, :-1]).reshape(-1, 270), seed_batch[:, 1:].reshape(-1)
        )
        train_loss.backward()
        optimizer.step()
        model.eval()
        encoded = [[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] * 8]
        result = compare_fp32_int8(model, encoded, context=8, vocab_size=270, repeats=3)
        print("CPU INT8 weight-only smoke comparison:", json.dumps(result, sort_keys=True))
        for key in ("serialized_state_bytes", "tokens_per_second", "mean_loss", "perplexity"):
            self.assertGreater(result["fp32"][key], 0)
            self.assertGreater(result["int8_weight_only"][key], 0)
        self.assertIn("quality_delta_mean_loss_int8_minus_fp32", result)
        self.assertIn("persistent_memory_ratio_int8_over_fp32", result)
        self.assertIn("serialized_size_ratio_int8_over_fp32", result)
        self.assertIn("speed_ratio_int8_over_fp32", result)


if __name__ == "__main__":
    unittest.main()
