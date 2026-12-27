import json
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

    def test_notebook_hashes_original_file_bytes_before_decoding(self):
        notebook = self.load_notebook()
        source = "\n".join(
            "".join(cell["source"])
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        )
        self.assertIn("original_bytes = path.read_bytes()", source)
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
