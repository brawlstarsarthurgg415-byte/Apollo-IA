import ast
import json
import unittest
from pathlib import Path

import torch

from apollo.model import (
    ApolloConfig,
    ApolloLM,
    count_unique_parameters,
    estimate_unique_parameter_count,
)


def load_notebook_parameter_helpers():
    notebook_path = Path(__file__).resolve().parents[1] / "kaggle" / "Apollo_Kaggle_Zero_Cost.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    wanted_functions = {
        "estimate_unique_parameter_count",
        "count_unique_parameters",
        "model_parameter_count",
    }
    selected = []
    found_functions = set()
    found_config = False

    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if not source.strip():
            continue
        tree = ast.parse(source, filename=str(notebook_path))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted_functions:
                selected.append(node)
                found_functions.add(node.name)
            elif isinstance(node, ast.ClassDef) and node.name == "ApolloConfig":
                selected.append(node)
                found_config = True

    if found_functions != wanted_functions or not found_config:
        raise AssertionError(
            "Kaggle notebook is missing its parameter-budget helpers or ApolloConfig."
        )

    namespace = {}
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, str(notebook_path), "exec"), namespace)
    return namespace


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = ApolloLM(ApolloConfig(vocab_size=280, context=16, width=16, layers=1, heads=2, dropout=0.0))
        self.model.eval()

    def test_forward_shape_and_backward(self):
        tokens = torch.randint(0, 280, (2, 12))
        logits = self.model(tokens)
        self.assertEqual(tuple(logits.shape), (2, 12, 280))
        logits.square().mean().backward()
        self.assertIsNotNone(self.model.token.weight.grad)
        self.assertTrue(torch.isfinite(self.model.token.weight.grad).all())

    def test_causal_mask_blocks_future_token(self):
        first = torch.tensor([[10, 11, 12, 13]])
        changed = torch.tensor([[10, 11, 99, 98]])
        with torch.no_grad():
            a = self.model(first)
            b = self.model(changed)
        self.assertTrue(torch.allclose(a[:, :2], b[:, :2], atol=1e-6, rtol=1e-6))

    def test_context_limit(self):
        with self.assertRaises(ValueError):
            self.model(torch.zeros((1, 17), dtype=torch.long))


class ModelParameterBudgetTests(unittest.TestCase):
    EXACT_LIMIT = 20_000_000
    BOUNDARY_CONFIG = {
        "vocab_size": 58_644,
        "context": 1,
        "width": 320,
        "layers": 1,
        "heads": 1,
        "dropout": 0.0,
    }

    def test_estimate_matches_real_unique_count_at_exact_limit(self):
        config = ApolloConfig(**self.BOUNDARY_CONFIG)
        self.assertEqual(config.estimated_parameter_count, self.EXACT_LIMIT)
        model = ApolloLM(config)
        self.assertIs(model.token.weight, model.head.weight)
        actual = count_unique_parameters(model)
        self.assertEqual(actual, self.EXACT_LIMIT)
        self.assertEqual(
            actual,
            estimate_unique_parameter_count(
                config.vocab_size, config.context, config.width, config.layers
            ),
        )

    def test_configuration_one_context_position_over_limit_is_rejected(self):
        over_limit = dict(self.BOUNDARY_CONFIG, context=2)
        self.assertEqual(
            estimate_unique_parameter_count(
                over_limit["vocab_size"], over_limit["context"],
                over_limit["width"], over_limit["layers"]
            ),
            self.EXACT_LIMIT + 320,
        )
        with self.assertRaisesRegex(ValueError, "limite local"):
            ApolloConfig(**over_limit)

    def test_notebook_enforces_same_limit_and_counts_unique_model_parameters(self):
        namespace = load_notebook_parameter_helpers()
        NotebookConfig = namespace["ApolloConfig"]
        self.assertEqual(NotebookConfig.MAX_PARAMETERS, ApolloConfig.MAX_PARAMETERS)

        exact = NotebookConfig(**self.BOUNDARY_CONFIG)
        self.assertEqual(exact.estimated_parameter_count, self.EXACT_LIMIT)

        with self.assertRaisesRegex(ValueError, "limite local"):
            NotebookConfig(**dict(self.BOUNDARY_CONFIG, context=2))

        small = NotebookConfig(
            vocab_size=280, context=16, width=16, layers=1, heads=2, dropout=0.0
        )
        model = ApolloLM(small)
        self.assertEqual(
            namespace["model_parameter_count"](model),
            small.estimated_parameter_count,
        )


if __name__ == "__main__":
    unittest.main()
