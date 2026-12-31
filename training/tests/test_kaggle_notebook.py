import json
import hashlib
import re
import os
import tempfile
import unittest
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "kaggle" / "Apollo_Kaggle_Zero_Cost.ipynb"

class KaggleNotebookTests(unittest.TestCase):
    def load_notebook(self):
        return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    def test_notebook_is_valid_and_all_code_cells_compile(self):
        notebook = self.load_notebook()
        self.assertEqual(notebook["nbformat"], 4)
        self.assertGreaterEqual(len(notebook["cells"]), 6)
        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for index, cell in enumerate(code_cells):
            source = "".join(cell["source"])
            compile(source, f"{NOTEBOOK_PATH.name}:cell-{index}", "exec")

    def test_no_pretrained_or_external_inference_dependencies(self):
        notebook = self.load_notebook()
        source = "\n".join(
            "".join(cell["source"])
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ).lower()
        forbidden = ("from_pretrained", "torch.hub.load", "requests.get(", "urllib.request.urlopen",
                     "pip install", "huggingface_hub", "openai.chat.completions")
        for marker in forbidden:
            self.assertNotIn(marker, source)

    def test_notebook_has_cpu_fallback_and_checkpoint_resume(self):
        notebook = self.load_notebook()
        source = "\n".join(
            "".join(cell["source"])
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        self.assertIn("torch.cuda.is_available()", source)
        self.assertIn("checkpoint.pt", source)
        self.assertIn("train_fingerprint", source)
        self.assertIn("validation_fingerprint", source)
        self.assertIn("weights_only=True", source)


    def test_notebook_checkpoint_tokenizer_and_manifest_paths_use_no_follow_helpers(self):
        notebook = self.load_notebook()
        helpers = "".join(notebook["cells"][1]["source"])
        data_cell = "".join(notebook["cells"][3]["source"])
        tokenizer_cell = "".join(notebook["cells"][4]["source"])
        checkpoint_cell = "".join(notebook["cells"][5]["source"])
        resume_cell = "".join(notebook["cells"][6]["source"])
        summary_cell = "".join(notebook["cells"][7]["source"])
        self.assertIn("O_NOFOLLOW", helpers)
        self.assertIn("O_EXCL", helpers)
        self.assertIn("secrets.token_hex(16)", helpers)
        self.assertIn("safe_read_bytes(manifest", data_cell)
        self.assertIn("safe_read_bytes(path", data_cell)
        self.assertIn("atomic_write_file(path", tokenizer_cell)
        self.assertIn("safe_read_bytes(path", tokenizer_cell)
        self.assertIn("atomic_write_file(", checkpoint_cell)
        self.assertIn("open_verified_file(checkpoint_path", resume_cell)
        self.assertIn("atomic_write_file(summary_path", summary_cell)
        self.assertNotIn("checkpoint.pt.tmp", checkpoint_cell)
        self.assertNotIn("tokenizer.json.tmp", checkpoint_cell)
        self.assertNotIn("os.replace(", checkpoint_cell)

    def test_notebook_file_helpers_reject_symlinks_and_open_time_swap(self):
        import ast
        import contextlib
        import secrets
        import stat
        from unittest.mock import patch

        notebook = self.load_notebook()
        source = "".join(notebook["cells"][1]["source"])
        tree = ast.parse(source)
        names = {
            "_safe_absolute_path", "_safe_open_directory_chain", "_safe_signature",
            "_safe_entry_signature", "open_verified_file", "safe_read_bytes",
            "safe_file_size", "atomic_write_file",
        }
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                nodes.append(node)
            elif isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "SAFE_FILE_API"
                for target in node.targets
            ):
                nodes.append(node)
        namespace = {
            "os": os, "stat": stat, "secrets": secrets,
            "contextmanager": contextlib.contextmanager, "Path": Path,
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "notebook-safe-file-helpers", "exec"), namespace)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sentinel = root / "sentinel"
            sentinel.write_text("untouched", encoding="utf-8")
            link = root / "tokenizer.json"
            try:
                link.symlink_to(sentinel)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            with self.assertRaises(OSError):
                namespace["safe_read_bytes"](link, 1024)
            with self.assertRaises(OSError):
                namespace["atomic_write_file"](link, lambda handle: handle.write(b"changed"))
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "untouched")

            link.unlink()
            temp_link = root / ".tokenizer.json.apollo-fixed.tmp"
            temp_link.symlink_to(sentinel)
            with patch.object(secrets, "token_hex", return_value="fixed"):
                with self.assertRaises(OSError):
                    namespace["atomic_write_file"](link, lambda handle: handle.write(b"changed"))
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "untouched")
            temp_link.unlink()

            manifest = root / "manifest.jsonl"
            outside = root / "outside.jsonl"
            manifest.write_text('{"safe":true}', encoding="utf-8")
            outside.write_text("sentinel", encoding="utf-8")
            real_open = os.open
            swapped = {"done": False}

            def racing_open(name, *args, **kwargs):
                if name == "manifest.jsonl" and kwargs.get("dir_fd") is not None and not swapped["done"]:
                    swapped["done"] = True
                    manifest.unlink()
                    manifest.symlink_to(outside)
                return real_open(name, *args, **kwargs)

            with patch.object(os, "open", side_effect=racing_open):
                with self.assertRaises(OSError):
                    namespace["safe_read_bytes"](manifest, 1024)
            self.assertTrue(swapped["done"])
            self.assertEqual(outside.read_text(encoding="utf-8"), "sentinel")

    def test_notebook_supports_selected_primary_gpu_for_one_and_two_modes(self):
        import ast
        notebook = self.load_notebook()
        source = "".join(notebook["cells"][1]["source"])
        self.assertIn("APOLLO_GPU_INDEX", source)
        self.assertIn("gpu_index_requested", "".join(notebook["cells"][7]["source"]))
        self.assertIn("verify_two_gpu_work", "".join(notebook["cells"][5]["source"]))
        self.assertIn("multi_gpu_work_verified", "".join(notebook["cells"][7]["source"]))
        tree = ast.parse(source)
        selector = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "select_gpu_device_ids")
        namespace = {}
        exec(compile(ast.Module(body=[selector], type_ignores=[]), "notebook-gpu-selector", "exec"), namespace)
        choose = namespace["select_gpu_device_ids"]
        self.assertEqual(choose("one", 1, 2), ([1], None))
        self.assertEqual(choose("two", 1, 2), ([1, 0], None))
        self.assertEqual(choose("two", 0, 1)[0], [0])
        self.assertEqual(choose("one", 1, 1)[0], [])
        self.assertEqual(choose("auto", 0, 0)[0], [])

    def test_multi_gpu_probe_requires_finite_loss_and_gradients_and_is_not_a_training_step(self):
        notebook = self.load_notebook()
        helper = "".join(notebook["cells"][5]["source"])
        training = "".join(notebook["cells"][6]["source"])
        summary = "".join(notebook["cells"][7]["source"])
        self.assertIn("torch.isfinite(probe_loss)", helper)
        self.assertIn("torch.isfinite(gradient)", helper)
        self.assertIn("backward_finite_device_ids", helper)
        self.assertIn("cpu_rng = torch.get_rng_state()", helper)
        self.assertIn("cuda_rng = torch.cuda.get_rng_state_all()", helper)
        self.assertIn("torch.set_rng_state(cpu_rng)", helper)
        self.assertIn("torch.cuda.set_rng_state_all(cuda_rng)", helper)
        self.assertLess(
            helper.index("model_base.zero_grad(set_to_none=True)"),
            helper.index("probe_logits = model(probe_x)"),
        )
        self.assertIn('"probe_is_training_step": False', helper)
        self.assertIn('"status": "verified_probe_forward_backward_finite"', helper)
        self.assertIn('GPU_PROBE.get("probe_gradients_finite") is True', summary)
        self.assertIn("backward_finite_device_ids", summary)
        self.assertLess(
            training.index("OPTIMIZER.zero_grad(set_to_none=True)"),
            training.index("logits = MODEL(inputs)"),
        )
        self.assertIn("finite_loss_steps", summary)
        self.assertIn("finite_gradient_steps", summary)

    def test_notebook_held_out_tasks_are_checked_against_both_splits(self):
        notebook = self.load_notebook()
        source = "".join(notebook["cells"][3]["source"])
        self.assertIn("HELD_OUT_EVALUATION_TASKS", source)
        self.assertIn('(("training", train_docs), ("validation", val_docs))', source)
        self.assertIn("cannot rule out semantic leakage", source)

    def test_notebook_validator_flags_evaluation_overlap_in_train_and_validation(self):
        notebook = self.load_notebook()
        source = "".join(notebook["cells"][3]["source"])
        source = source.split("\nif DATA_ROOT is None:", 1)[0]
        namespace = {
            "Path": Path, "hashlib": hashlib, "json": json, "re": re,
            # This test executes only the validator cell; exercise it with a bounded synthetic reader.
            "safe_read_bytes": lambda path, maximum_bytes: path.read_bytes()[: maximum_bytes + 1],
        }
        exec(compile(source, "notebook-data-validation", "exec"), namespace)
        tasks = namespace["HELD_OUT_EVALUATION_TASKS"]
        prompt, criteria = tasks[0][1], tasks[0][2]
        evaluation_text = prompt + "\n" + "\n".join(criteria)

        for target_split in ("corpus", "validation"):
            with self.subTest(target_split=target_split), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                train_dir, val_dir = root / "corpus", root / "validation"
                train_dir.mkdir()
                val_dir.mkdir()
                train_text = evaluation_text if target_split == "corpus" else "unrelated training fixture"
                val_text = evaluation_text if target_split == "validation" else "independent validation fixture"
                for folder, filename, text, split, source_id, project in (
                    (train_dir, "train.txt", train_text, "corpus", "train-source", "train-project"),
                    (val_dir, "validation.txt", val_text, "validation", "validation-source", "validation-project"),
                ):
                    (folder / filename).write_text(text, encoding="utf-8")
                    row = {
                        "source_id": source_id, "project": project, "split": split,
                        "license": "MIT", "attribution": "Original synthetic test fixture",
                        "url": "https://example.invalid/apollo-fixture", "revision": "test-v1",
                        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "file": filename, "human_reviewed": True,
                    }
                    (folder / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
                expected_split_name = "training" if target_split == "corpus" else "validation"
                with self.assertRaisesRegex(ValueError, "held-out evaluation tasks in " + expected_split_name):
                    namespace["validate_external_data"](root)

    def test_notebook_hashes_original_file_bytes_before_decoding(self):
        notebook = self.load_notebook()
        source = "\n".join(
            "".join(cell["source"])
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        self.assertIn("original_bytes = safe_read_bytes(path, 20_000_000)", source)
        self.assertIn("hashlib.sha256(original_bytes).hexdigest()", source)

    def test_end_to_end_cpu_smoke_training_and_evaluation(self):
        notebook = self.load_notebook()
        old_smoke = os.environ.get("APOLLO_KAGGLE_SMOKE_TEST")
        old_root = os.environ.get("APOLLO_RUN_ROOT")
        old_resume = os.environ.get("APOLLO_RESUME_FROM")
        with tempfile.TemporaryDirectory() as temp:
            os.environ["APOLLO_KAGGLE_SMOKE_TEST"] = "1"
            first_run_root = Path(temp) / "session_one"
            second_run_root = Path(temp) / "session_two"
            os.environ["APOLLO_RUN_ROOT"] = str(first_run_root)
            os.environ.pop("APOLLO_RESUME_FROM", None)
            namespace = {"__name__": "__main__"}
            try:
                for index, cell in enumerate(notebook["cells"]):
                    if cell["cell_type"] == "code":
                        source = "".join(cell["source"])
                        exec(compile(source, f"notebook-cell-{index}", "exec"), namespace)
                result = namespace["TRAINING_SUMMARY"]
                self.assertFalse(result["pretrained_weights"])
                self.assertGreater(result["parameters"], 0)
                self.assertGreater(result["evaluation"]["tokens_evaluated"], 0)
                self.assertEqual(result["gpu_probe"]["status"], "not_requested")
                self.assertEqual(result["gpu_training_evidence"]["forward_device_ids"], [])
                self.assertEqual(result["gpu_training_evidence"]["backward_device_ids"], [])
                self.assertFalse(result["multi_gpu_work_verified"])
                self.assertEqual(result["finite_loss_steps"], result["steps_this_session"])
                self.assertEqual(result["finite_gradient_steps"], result["steps_this_session"])
                self.assertTrue((first_run_root / "apollo_checkpoint" / "checkpoint.pt").is_file())
                self.assertTrue((first_run_root / "apollo_checkpoint" / "tokenizer.json").is_file())

                # Simula outra sessão Kaggle: diretório de saída novo e checkpoint anterior anexado como Input.
                os.environ["APOLLO_RUN_ROOT"] = str(second_run_root)
                os.environ["APOLLO_RESUME_FROM"] = str(first_run_root / "apollo_checkpoint" / "checkpoint.pt")
                resumed_namespace = {"__name__": "__main__"}
                for index, cell in enumerate(notebook["cells"]):
                    if cell["cell_type"] == "code":
                        source = "".join(cell["source"])
                        exec(compile(source, f"resume-notebook-cell-{index}", "exec"), resumed_namespace)
                resumed_result = resumed_namespace["TRAINING_SUMMARY"]
                self.assertEqual(resumed_result["step"], 4)
                self.assertEqual(resumed_result["steps_this_session"], 2)
                self.assertEqual(resumed_result["finite_loss_steps"], 2)
                self.assertEqual(resumed_result["finite_gradient_steps"], 2)
                self.assertTrue((second_run_root / "apollo_checkpoint" / "checkpoint.pt").is_file())
            finally:
                if old_smoke is None:
                    os.environ.pop("APOLLO_KAGGLE_SMOKE_TEST", None)
                else:
                    os.environ["APOLLO_KAGGLE_SMOKE_TEST"] = old_smoke
                if old_root is None:
                    os.environ.pop("APOLLO_RUN_ROOT", None)
                else:
                    os.environ["APOLLO_RUN_ROOT"] = old_root
                if old_resume is None:
                    os.environ.pop("APOLLO_RESUME_FROM", None)
                else:
                    os.environ["APOLLO_RESUME_FROM"] = old_resume

if __name__ == "__main__":
    unittest.main()
