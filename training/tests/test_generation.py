import unittest
import contextlib
import io
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from apollo.model import ApolloConfig, ApolloLM
from apollo.tokenizer import ByteBPETokenizer
from apollo.quantization import Int8WeightLinear
from generate import build_parser, main, prepare_generation_model
from apollo.inference import ApolloInference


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

    def test_parser_accepts_selected_gpu_index(self):
        args = build_parser().parse_args(["--prompt", "teste", "--gpu-mode", "one", "--gpu-index", "1"])
        self.assertEqual(args.gpu_mode, "one")
        self.assertEqual(args.gpu_index, 1)

    def test_generate_cli_uses_shared_checkpoint_validator(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tokenizer = ByteBPETokenizer.train(["fixture original"], vocab_size=260)
            config = ApolloConfig(tokenizer.vocab_size, context=16, width=8, layers=1, heads=2)
            model = ApolloLM(config)
            state = {"step": 1, "config": config.to_dict(), "model": model.state_dict()}
            state["model"]["token.weight"] = torch.zeros((1, 1))
            checkpoint = root / "checkpoint.pt"
            torch.save(state, checkpoint)
            tokenizer.save(root / "tokenizer.json")
            argv = [
                "generate.py", "--checkpoint", str(checkpoint), "--prompt", "Oi",
                "--gpu-mode", "one", "--gpu-index", "999",
            ]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "Dimensão incompatível"):
                    main()

    def test_generate_cli_rejects_nonfinite_temperature(self):
        argv = ["generate.py", "--prompt", "Oi", "--temperature", "nan"]
        with patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit):
                main()

    def test_int8_dynamic_name_is_rejected_as_not_implemented(self):
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--prompt", "teste", "--precision", "int8-dynamic"])


    def test_generate_cli_executes_with_verified_int8_weight_only_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tokenizer = ByteBPETokenizer.train(
                ["def soma(a, b): return a + b\n" * 4], vocab_size=270
            )
            config = ApolloConfig(
                vocab_size=tokenizer.vocab_size, context=16, width=16,
                layers=1, heads=2, dropout=0.0,
            )
            source_model = ApolloLM(config)
            checkpoint_path = root / "checkpoint.pt"
            tokenizer.save(root / "tokenizer.json")
            torch.save(
                {"step": 3, "config": config.to_dict(), "model": source_model.state_dict()},
                checkpoint_path,
            )
            argv = [
                "generate.py", "--checkpoint", str(checkpoint_path),
                "--prompt", "def soma", "--tokens", "1",
                "--precision", "int8-weight-only", "--gpu-mode", "one",
            ]
            output = io.StringIO()
            with patch.object(sys, "argv", argv), patch.object(
                ApolloInference, "generate", return_value="Resposta de teste determinística."
            ), contextlib.redirect_stdout(output):
                self.assertEqual(main(), 0)
            rendered = output.getvalue()
            self.assertIn("Quantização confirmada:", rendered)
            self.assertIn("qweight=torch.int8", rendered)
            self.assertIn("cálculo Linear desquantiza os pesos para FP32 em CPU", rendered)
            self.assertIn("Resposta experimental da Apollo", rendered)


if __name__ == "__main__":
    unittest.main()
