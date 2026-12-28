import ast
import json
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

from apollo.model import (
    ApolloConfig,
    ApolloLM,
    count_unique_parameters,
    estimate_unique_parameter_count,
)


def load_notebook_model_api():
    notebook_path = Path(__file__).resolve().parents[1] / "kaggle" / "Apollo_Kaggle_Zero_Cost.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    wanted_functions = {
        "estimate_unique_parameter_count",
        "validate_model_config",
        "count_unique_parameters",
        "model_parameter_count",
    }
    wanted_classes = {"ApolloConfig", "ApolloLM"}
    wanted_assignments = {"MAX_MODEL_PARAMETERS"}
    selected = []
    found_functions = set()
    found_classes = set()
    found_assignments = set()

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
            elif isinstance(node, ast.ClassDef) and node.name in wanted_classes:
                selected.append(node)
                found_classes.add(node.name)
            elif isinstance(node, ast.Assign):
                assigned_names = {
                    target.id for target in node.targets if isinstance(target, ast.Name)
                }
                if assigned_names & wanted_assignments:
                    selected.append(node)
                    found_assignments.update(assigned_names & wanted_assignments)

    if (found_functions != wanted_functions or found_classes != wanted_classes
            or found_assignments != wanted_assignments):
        raise AssertionError(
            "Kaggle notebook is missing its Apollo model/configuration or parameter-budget helpers."
        )

    namespace = {"torch": torch, "nn": nn}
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

    SMALL_CONFIG = {
        "vocab_size": 280,
        "context": 16,
        "width": 16,
        "layers": 1,
        "heads": 2,
        "dropout": 0.0,
    }

    def test_estimate_matches_real_unique_count_at_exact_limit(self):
        config = ApolloConfig(**self.BOUNDARY_CONFIG)
        self.assertEqual(config.estimated_parameter_count, self.EXACT_LIMIT)
        model = ApolloLM(config)
        self.assertIs(model.token.weight, model.head.weight)
        actual = count_unique_parameters(model)
        self.assertEqual(actual, self.EXACT_LIMIT)
        self.assertEqual(actual, config.estimated_parameter_count)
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

    def test_main_model_revalidates_mutated_config_before_allocating_tensors(self):
        config = ApolloConfig(**dict(self.SMALL_CONFIG, width=320, heads=1))
        config.MAX_PARAMETERS = 100_000_000  # instance shadow must not raise the hard ceiling
        config.vocab_size = 65_536
        with mock.patch("apollo.model.nn.Embedding") as embedding:
            with self.assertRaisesRegex(ValueError, "limite local"):
                ApolloLM(config)
            embedding.assert_not_called()

    def test_notebook_model_revalidates_mutated_config_before_allocating_tensors(self):
        namespace = load_notebook_model_api()
        NotebookConfig = namespace["ApolloConfig"]
        NotebookLM = namespace["ApolloLM"]
        config = NotebookConfig(**dict(self.SMALL_CONFIG, width=320, heads=1))
        config.MAX_PARAMETERS = 100_000_000  # instance shadow must not raise the hard ceiling
        config.vocab_size = 65_536
        with mock.patch.object(nn, "Embedding") as embedding:
            with self.assertRaisesRegex(ValueError, "limite local"):
                NotebookLM(config)
            embedding.assert_not_called()


    def test_main_model_keeps_validated_config_snapshot(self):
        config = ApolloConfig(**self.SMALL_CONFIG)
        model = ApolloLM(config)
        config.context = 8192
        self.assertEqual(model.config.context, self.SMALL_CONFIG["context"])
        self.assertIsNot(model.config, config)

    def test_notebook_model_keeps_validated_config_snapshot(self):
        namespace = load_notebook_model_api()
        NotebookConfig = namespace["ApolloConfig"]
        NotebookLM = namespace["ApolloLM"]
        config = NotebookConfig(**self.SMALL_CONFIG)
        model = NotebookLM(config)
        config.context = 8192
        self.assertEqual(model.config.context, self.SMALL_CONFIG["context"])
        self.assertIsNot(model.config, config)

    def test_actual_notebook_model_matches_main_model_parameter_count(self):
        namespace = load_notebook_model_api()
        NotebookConfig = namespace["ApolloConfig"]
        NotebookLM = namespace["ApolloLM"]
        main_model = ApolloLM(ApolloConfig(**self.SMALL_CONFIG))
        notebook_model = NotebookLM(NotebookConfig(**self.SMALL_CONFIG))

        self.assertIs(main_model.token.weight, main_model.head.weight)
        self.assertIs(notebook_model.token.weight, notebook_model.head.weight)
        main_count = count_unique_parameters(main_model)
        notebook_count = namespace["model_parameter_count"](notebook_model)
        self.assertEqual(main_count, notebook_count)
        self.assertEqual(main_count, ApolloConfig(**self.SMALL_CONFIG).estimated_parameter_count)
        self.assertEqual(
            notebook_count,
            NotebookConfig(**self.SMALL_CONFIG).estimated_parameter_count,
        )

    def test_notebook_boundary_and_over_limit_match_main_configuration(self):
        namespace = load_notebook_model_api()
        NotebookConfig = namespace["ApolloConfig"]
        self.assertEqual(NotebookConfig.MAX_PARAMETERS, ApolloConfig.MAX_PARAMETERS)
        exact = NotebookConfig(**self.BOUNDARY_CONFIG)
        self.assertEqual(exact.estimated_parameter_count, self.EXACT_LIMIT)
        with self.assertRaisesRegex(ValueError, "limite local"):
            NotebookConfig(**dict(self.BOUNDARY_CONFIG, context=2))


if __name__ == "__main__":
    unittest.main()
