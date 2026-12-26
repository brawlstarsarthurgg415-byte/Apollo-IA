import unittest

import torch
from torch import nn

from apollo.model import ApolloConfig, ApolloLM
from apollo.quantization import Int8WeightLinear
from generate import build_parser, prepare_generation_model


class GenerationPrecisionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.model = ApolloLM(
            ApolloConfig(vocab_size=270, context=8, width=16, layers=1, heads=2, dropout=0.0)
        ).eval()

    def test_int8_weight_only_replaces_linear_layers_with_int8_buffers(self):
        model, converted = prepare_generation_model(self.model, "int8-weight-only")
        self.assertGreater(converted, 0)
        quantized_layers = [module for module in model.modules() if isinstance(module, Int8WeightLinear)]
        self.assertEqual(len(quantized_layers), converted)
        self.assertTrue(all(module.qweight.dtype == torch.int8 for module in quantized_layers))
        self.assertTrue(any(
            isinstance(module, Int8WeightLinear)
            for module in model.modules()
        ))
        inputs = torch.randint(0, 270, (1, 6), dtype=torch.long)
        with torch.no_grad():
            output = model(inputs)
        self.assertEqual(tuple(output.shape), (1, 6, 270))
        self.assertTrue(torch.isfinite(output).all())

    def test_fp32_keeps_linear_layers_unquantized(self):
        model, converted = prepare_generation_model(self.model, "fp32")
        self.assertEqual(converted, 0)
        self.assertTrue(any(isinstance(module, nn.Linear) for module in model.modules()))
        self.assertFalse(any(isinstance(module, Int8WeightLinear) for module in model.modules()))

    def test_int8_dynamic_name_is_rejected_as_not_implemented(self):
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--prompt", "teste", "--precision", "int8-dynamic"])


if __name__ == "__main__":
    unittest.main()
