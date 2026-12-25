import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from evaluate import evaluate
from train import train, validate_split


class TrainingSmokeTests(unittest.TestCase):
    def _write_manifest(self, folder, documents, source_id, project, split):
        rows = []
        for name, text in documents:
            rows.append({
                "source_id": source_id, "project": project, "split": split,
                "license": "MIT", "attribution": "Apollo IA original synthetic test fixture",
                "url": "https://example.invalid/apollo-synthetic-fixture", "revision": "test-fixture-v1",
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "file": name, "human_reviewed": True,
            })
        (folder / "manifest.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def _dataset(self, root):
        train_dir = root / "corpus"
        val_dir = root / "validation"
        train_dir.mkdir()
        val_dir.mkdir()
        train_docs = [
            ("train_a.txt", "def soma(a, b):\n    return a + b\n" * 20),
            ("train_b.txt", "def dobro(valor):\n    return valor * 2\n" * 20),
        ]
        val_docs = [("validacao.txt", "def subtrai(a, b):\n    return a - b\n" * 20)]
        for name, text in train_docs:
            (train_dir / name).write_text(text, encoding="utf-8")
        for name, text in val_docs:
            (val_dir / name).write_text(text, encoding="utf-8")
        self._write_manifest(train_dir, train_docs, "project-treino", "repo-treino", "corpus")
        self._write_manifest(val_dir, val_docs, "project-validacao", "repo-validacao", "validation")
        return train_dir, val_dir

    def test_missing_independent_validation_is_an_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir = root / "corpus"
            train_dir.mkdir()
            (train_dir / "only.txt").write_text("print('train') " * 20, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Validation"):
                validate_split(train_dir, root / "missing-validation")

    def test_manifest_rejects_license_outside_allowlist(self):
        with tempfile.TemporaryDirectory() as temp:
            train_dir, val_dir = self._dataset(Path(temp))
            rows = json.loads((train_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()[0])
            rows["license"] = "NOASSERTION"
            (train_dir / "manifest.jsonl").write_text(json.dumps(rows) + "\\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "License is not in the Apollo allowlist"):
                validate_split(train_dir, val_dir)

    def test_missing_manifest_is_an_error(self):
        with tempfile.TemporaryDirectory() as temp:
            train_dir, val_dir = self._dataset(Path(temp))
            (val_dir / "manifest.jsonl").unlink()
            with self.assertRaisesRegex(ValueError, "manifest is missing"):
                validate_split(train_dir, val_dir)

    def test_manifest_must_cover_every_file_and_match_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            train_dir, val_dir = self._dataset(Path(temp))
            (train_dir / "train_b.txt").write_text("alterado", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                validate_split(train_dir, val_dir)

    def test_same_text_cannot_be_in_both_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir, val_dir = root / "corpus", root / "validation"
            train_dir.mkdir()
            val_dir.mkdir()
            sample = "def f(): return 1\n" * 20
            (train_dir / "a.txt").write_text(sample, encoding="utf-8")
            (val_dir / "b.txt").write_text(sample, encoding="utf-8")
            self._write_manifest(train_dir, [("a.txt", sample)], "train-source", "train-project", "corpus")
            self._write_manifest(val_dir, [("b.txt", sample)], "val-source", "val-project", "validation")
            with self.assertRaisesRegex(ValueError, "duplicates"):
                validate_split(train_dir, val_dir)

    def test_same_project_cannot_leak_across_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            train_dir, val_dir = self._dataset(Path(temp))
            self._write_manifest(
                val_dir, [("validacao.txt", (val_dir / "validacao.txt").read_text(encoding="utf-8"))],
                "other-source", "repo-treino", "validation",
            )
            with self.assertRaisesRegex(ValueError, "same source/project"):
                validate_split(train_dir, val_dir)

    def test_near_duplicates_are_flagged(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir, val_dir = root / "corpus", root / "validation"
            train_dir.mkdir()
            val_dir.mkdir()
            train_text = "\n".join(f"def calculate_value(item): return item + {i % 3}" for i in range(80))
            val_text = train_text.replace("calculate_value", "calculate_result", 1)
            (train_dir / "a.txt").write_text(train_text, encoding="utf-8")
            (val_dir / "b.txt").write_text(val_text, encoding="utf-8")
            self._write_manifest(train_dir, [("a.txt", train_text)], "source-a", "project-a", "corpus")
            self._write_manifest(val_dir, [("b.txt", val_text)], "source-b", "project-b", "validation")
            with self.assertRaisesRegex(ValueError, "near-duplicate"):
                validate_split(train_dir, val_dir)

    def test_real_pytorch_smoke_training_and_checkpoint_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir, val_dir = self._dataset(root)
            out = root / "runs" / "apollo-smoke"
            args = SimpleNamespace(
                data=str(train_dir), validation_data=str(val_dir), out=str(out),
                steps=2, batch_size=2, context=8, width=16, layers=1, heads=2,
                vocab_size=270, lr=1e-3, checkpoint_every=1, log_every=1, seed=11, resume=False,
            )
            summary = train(args)
            self.assertEqual(summary["steps"], 2)
            checkpoint = out / "checkpoint.pt"
            self.assertTrue(checkpoint.exists())
            self.assertTrue((out / "tokenizer.json").exists())
            result = evaluate(train_dir, val_dir, checkpoint)
            self.assertEqual(result["checkpoint_step"], 2)
            self.assertGreater(result["tokens_evaluated"], 0)


if __name__ == "__main__":
    unittest.main()
