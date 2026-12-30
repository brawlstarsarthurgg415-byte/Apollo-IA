import hashlib
import json
import shutil
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
from evaluate import evaluate, perplexity_from_mean_loss
from train import (
    build_parser, train, validate_split, load_texts, _safe_checkpoint_save,
    _validate_learning_rate, _require_finite_tensor, _assert_finite_gradients,
    _assert_finite_weights,
)


class TrainingSmokeTests(unittest.TestCase):
    def _write_manifest(self, folder, documents, source_id, project, split):
        rows = []
        for name, text in documents:
            rows.append({
                "source_id": source_id, "project": project, "split": split,
                "license": "MIT", "attribution": "Apollo IA original synthetic test fixture",
                "url": "https://raw.githubusercontent.com/apollo-fixtures/synthetic-training/main/fixture.py", "revision": "test-fixture-v1",
                "sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest(),
                "file": name, "human_reviewed": True,
                "license_verified": True, "terms_reviewed": True, "robots_reviewed": True,
                "privacy_reviewed": True, "approved": True,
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
            (train_dir / "manifest.jsonl").write_text(json.dumps(rows) + "\n", encoding="utf-8")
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
                "other-source", "REPO-TREINO", "validation",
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

    def test_validation_split_also_rejects_public_evaluation_task_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            train_dir, val_dir = self._dataset(Path(temp))
            task_path = Path(__file__).resolve().parents[1] / "evaluation" / "code_tasks.jsonl"
            task = json.loads(task_path.read_text(encoding="utf-8").splitlines()[0])
            copied = task["prompt"] + "\n" + "\n".join(task["acceptance_criteria"])
            (val_dir / "validacao.txt").write_text(copied, encoding="utf-8")
            self._write_manifest(
                val_dir, [("validacao.txt", copied)],
                "project-validacao", "repo-validacao", "validation",
            )
            with self.assertRaisesRegex(ValueError, "overlap.*validation"):
                validate_split(train_dir, val_dir)

    def test_manifest_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            train_dir, val_dir = self._dataset(Path(temp))
            manifest = train_dir / "manifest.jsonl"
            outside = Path(temp) / "outside-manifest.jsonl"
            outside.write_text(manifest.read_text(encoding="utf-8"), encoding="utf-8")
            manifest.unlink()
            try:
                manifest.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            with self.assertRaisesRegex(ValueError, "symbolic-link"):
                validate_split(train_dir, val_dir)
            self.assertTrue(outside.is_file())

    def test_manifest_symlink_swap_between_inspection_and_open_is_rejected(self):
        import apollo.safe_files as safe_files
        with tempfile.TemporaryDirectory() as temp:
            train_dir, val_dir = self._dataset(Path(temp))
            manifest = train_dir / "manifest.jsonl"
            outside = Path(temp) / "outside-manifest.jsonl"
            outside.write_text(manifest.read_text(encoding="utf-8"), encoding="utf-8")
            real_open = safe_files.os.open
            swapped = {"done": False}

            def racing_open(path, *args, **kwargs):
                if path == "manifest.jsonl" and kwargs.get("dir_fd") is not None and not swapped["done"]:
                    swapped["done"] = True
                    manifest.unlink()
                    manifest.symlink_to(outside)
                return real_open(path, *args, **kwargs)

            with patch("apollo.safe_files.os.open", side_effect=racing_open):
                with self.assertRaises(OSError):
                    validate_split(train_dir, val_dir)
            self.assertTrue(swapped["done"])
            self.assertTrue(outside.is_file())

    def test_resume_checkpoint_symlink_is_rejected_before_torch_load(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir, val_dir = self._dataset(root)
            out = root / "runs" / "resume-link"
            out.mkdir(parents=True)
            checkpoint = out / "checkpoint.pt"
            outside = root / "outside-checkpoint.pt"
            outside.write_bytes(b"synthetic sentinel")
            try:
                checkpoint.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            args = SimpleNamespace(
                data=str(train_dir), validation_data=str(val_dir), out=str(out),
                steps=1, batch_size=2, context=8, width=16, layers=1, heads=2,
                vocab_size=270, lr=1e-3, checkpoint_every=1, log_every=1,
                seed=31, resume=True, gpu_mode="one", checkpoint_reserve_mb=1,
            )
            with self.assertRaises(OSError):
                train(args)
            self.assertEqual(outside.read_bytes(), b"synthetic sentinel")

    def test_resume_checkpoint_symlink_swap_during_open_is_rejected(self):
        import apollo.safe_files as safe_files
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir, val_dir = self._dataset(root)
            out = root / "runs" / "resume-race"
            out.mkdir(parents=True)
            checkpoint = out / "checkpoint.pt"
            checkpoint.write_bytes(b"synthetic checkpoint placeholder")
            outside = root / "outside-checkpoint.pt"
            outside.write_bytes(b"outside sentinel")
            args = SimpleNamespace(
                data=str(train_dir), validation_data=str(val_dir), out=str(out),
                steps=1, batch_size=2, context=8, width=16, layers=1, heads=2,
                vocab_size=270, lr=1e-3, checkpoint_every=1, log_every=1,
                seed=32, resume=True, gpu_mode="one", checkpoint_reserve_mb=1,
            )
            real_open = safe_files.os.open
            swapped = {"done": False}

            def racing_open(path, *open_args, **kwargs):
                if path == "checkpoint.pt" and kwargs.get("dir_fd") is not None and not swapped["done"]:
                    swapped["done"] = True
                    checkpoint.unlink()
                    checkpoint.symlink_to(outside)
                return real_open(path, *open_args, **kwargs)

            with patch("apollo.safe_files.os.open", side_effect=racing_open):
                with self.assertRaises(OSError):
                    train(args)
            self.assertTrue(swapped["done"])
            self.assertEqual(outside.read_bytes(), b"outside sentinel")

    def test_real_pytorch_smoke_training_and_checkpoint_evaluation(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir, val_dir = self._dataset(root)
            out = root / "runs" / "apollo-smoke"
            args = SimpleNamespace(
                data=str(train_dir), validation_data=str(val_dir), out=str(out),
                steps=2, batch_size=2, context=8, width=16, layers=1, heads=2,
                vocab_size=270, lr=1e-3, checkpoint_every=1, log_every=1, seed=11, resume=False,
                gpu_mode="auto", checkpoint_reserve_mb=64,
            )
            summary = train(args)
            self.assertEqual(summary["steps"], 2)
            checkpoint = out / "checkpoint.pt"
            self.assertTrue(checkpoint.exists())
            self.assertTrue((out / "tokenizer.json").exists())
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(state["provenance"], {
                "initialization": "random_from_scratch",
                "pretrained_weights": False,
                "external_inference_api": False,
            })
            result = evaluate(train_dir, val_dir, checkpoint)
            self.assertEqual(result["checkpoint_step"], 2)
            self.assertGreater(result["tokens_evaluated"], 0)


    def test_manifest_hash_uses_original_file_bytes_with_crlf(self):
        with tempfile.TemporaryDirectory() as temp:
            train_dir, val_dir = self._dataset(Path(temp))
            train_path = train_dir / "train_a.txt"
            train_path.write_bytes(train_path.read_bytes().replace(b"\n", b"\r\n"))
            train_docs = [(p.name, p.read_text(encoding="utf-8")) for p in sorted(train_dir.glob("*.txt"))]
            self._write_manifest(train_dir, train_docs, "project-treino", "repo-treino", "corpus")
            train, validation = validate_split(train_dir, val_dir)
            self.assertEqual(train[0][2], hashlib.sha256(train_path.read_bytes()).hexdigest())
            self.assertIn("\r\n", train[0][1])


    def test_manifest_rejects_lf_normalized_hash_for_crlf_file(self):
        with tempfile.TemporaryDirectory() as temp:
            train_dir, val_dir = self._dataset(Path(temp))
            train_path = train_dir / "train_a.txt"
            original_bytes = train_path.read_bytes().replace(b"\n", b"\r\n")
            train_path.write_bytes(original_bytes)
            train_docs = [(p.name, p.read_bytes().decode("utf-8")) for p in sorted(train_dir.glob("*.txt"))]
            self._write_manifest(train_dir, train_docs, "project-treino", "repo-treino", "corpus")

            rows = [json.loads(line) for line in (train_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
            normalized_sha = hashlib.sha256(original_bytes.replace(b"\r\n", b"\n")).hexdigest()
            for row in rows:
                if row["file"] == "train_a.txt":
                    row["sha256"] = normalized_sha
            (train_dir / "manifest.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for original file bytes"):
                validate_split(train_dir, val_dir)

    def test_resume_restores_adamw_optimizer_state(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir, val_dir = self._dataset(root)
            out = root / "runs" / "apollo-resume"
            args = SimpleNamespace(
                data=str(train_dir), validation_data=str(val_dir), out=str(out),
                steps=2, batch_size=2, context=8, width=16, layers=1, heads=2,
                vocab_size=270, lr=1e-3, checkpoint_every=1, log_every=1, seed=19,
                resume=False, gpu_mode="one", checkpoint_reserve_mb=16,
            )
            first = train(args)
            self.assertFalse(first["optimizer_resumed"])
            checkpoint = out / "checkpoint.pt"
            state_one = torch.load(checkpoint, map_location="cpu", weights_only=True)
            step_one = max(int(value["step"].item()) for value in state_one["optimizer"]["state"].values())
            self.assertEqual(step_one, 2)
            args.resume = True
            args.steps = 1
            second = train(args)
            state_two = torch.load(checkpoint, map_location="cpu", weights_only=True)
            step_two = max(int(value["step"].item()) for value in state_two["optimizer"]["state"].values())
            self.assertTrue(second["optimizer_resumed"])
            self.assertEqual(second["steps"], 3)
            self.assertEqual(step_two, 3)
            self.assertGreater(second["optimizer_state_entries"], 0)


    def test_direct_training_split_scan_rejects_secrets_without_exposing_values(self):
        synthetic_token = "sk-proj-" + "z" * 36
        for split_name in ("training", "validation"):
            with self.subTest(split=split_name), tempfile.TemporaryDirectory() as temp:
                train_dir, val_dir = self._dataset(Path(temp))
                target = train_dir if split_name == "training" else val_dir
                text_path = target / ("train_a.txt" if split_name == "training" else "validacao.txt")
                text_path.write_text(
                    "synthetic fixture\nOPENAI_API_KEY=" + synthetic_token,
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "Potential secret/personal-data markers") as caught:
                    validate_split(train_dir, val_dir)
                self.assertIn("openai_api_key", str(caught.exception))
                self.assertNotIn(synthetic_token, str(caught.exception))
                self.assertIn("human review remains mandatory", str(caught.exception))

    def test_checkpoint_saver_does_not_follow_predictable_temp_symlink(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint.pt"
            outside = root / "protected-outside.bin"
            outside.write_bytes(b"outside-content")
            predictable_temp = root / ".checkpoint.pt.tmp"
            predictable_temp.symlink_to(outside)
            _safe_checkpoint_save({"step": 1}, checkpoint, estimated_bytes=10_000, reserve_bytes=1)
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(predictable_temp.is_symlink())
            self.assertEqual(outside.read_bytes(), b"outside-content")
            self.assertEqual(torch.load(checkpoint, map_location="cpu", weights_only=True)["step"], 1)

    def test_checkpoint_saver_refuses_symlink_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint.pt"
            outside = root / "outside.bin"
            outside.write_bytes(b"must-not-be-overwritten")
            checkpoint.symlink_to(outside)
            with self.assertRaisesRegex(OSError, "symbolic link"):
                _safe_checkpoint_save({"step": 1}, checkpoint, estimated_bytes=10_000, reserve_bytes=1)
            self.assertTrue(checkpoint.is_symlink())
            self.assertEqual(outside.read_bytes(), b"must-not-be-overwritten")

    def test_checkpoint_saver_refuses_destination_created_during_serialization(self):
        import torch
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint.pt"
            original_save = torch.save

            def create_unexpected_destination(payload, handle):
                original_save(payload, handle)
                checkpoint.write_bytes(b"unexpected-concurrent-destination")

            with patch("train.torch.save", side_effect=create_unexpected_destination):
                with self.assertRaisesRegex(OSError, "destination changed during serialization"):
                    _safe_checkpoint_save(
                        {"step": 1}, checkpoint, estimated_bytes=10_000, reserve_bytes=1
                    )
            self.assertEqual(checkpoint.read_bytes(), b"unexpected-concurrent-destination")
            self.assertEqual(list(checkpoint.parent.glob(".checkpoint.pt.apollo-*.tmp")), [])

    def test_resume_lr_policy_defaults_to_checkpoint_and_reports_mismatch(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir, val_dir = self._dataset(root)
            out = root / "runs" / "resume-lr-checkpoint"
            args = SimpleNamespace(
                data=str(train_dir), validation_data=str(val_dir), out=str(out),
                steps=1, batch_size=2, context=8, width=16, layers=1, heads=2,
                vocab_size=270, lr=1e-3, checkpoint_every=1, log_every=1, seed=37,
                resume=False, gpu_mode="one", checkpoint_reserve_mb=16,
            )
            train(args)
            args.resume = True
            args.steps = 1
            args.lr = 2e-3
            import contextlib
            import io
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = train(args)
            self.assertIn("Learning-rate mismatch on resume", output.getvalue())
            state = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
            self.assertTrue(result["learning_rate_mismatch"])
            self.assertEqual(result["resume_lr_policy"], "checkpoint")
            self.assertAlmostEqual(result["requested_learning_rate"], 2e-3)
            self.assertAlmostEqual(result["checkpoint_learning_rate"], 1e-3)
            self.assertAlmostEqual(result["effective_learning_rate"], 1e-3)
            self.assertAlmostEqual(state["optimizer"]["param_groups"][0]["lr"], 1e-3)

    def test_resume_lr_policy_can_apply_explicitly_requested_rate(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir, val_dir = self._dataset(root)
            out = root / "runs" / "resume-lr-requested"
            args = SimpleNamespace(
                data=str(train_dir), validation_data=str(val_dir), out=str(out),
                steps=1, batch_size=2, context=8, width=16, layers=1, heads=2,
                vocab_size=270, lr=1e-3, checkpoint_every=1, log_every=1, seed=41,
                resume=False, gpu_mode="one", checkpoint_reserve_mb=16,
            )
            train(args)
            args.resume = True
            args.steps = 1
            args.lr = 2e-3
            args.resume_lr_policy = "requested"
            result = train(args)
            state = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
            self.assertTrue(result["learning_rate_mismatch"])
            self.assertEqual(result["resume_lr_policy"], "requested")
            self.assertAlmostEqual(result["checkpoint_learning_rate"], 1e-3)
            self.assertAlmostEqual(result["effective_learning_rate"], 2e-3)
            self.assertAlmostEqual(state["optimizer"]["param_groups"][0]["lr"], 2e-3)

    def test_resume_rejects_changed_dataset_by_default_and_allows_explicit_revision_update(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir, val_dir = self._dataset(root)
            v1 = root / "runs" / "apollo-v001"
            args = SimpleNamespace(
                data=str(train_dir), validation_data=str(val_dir), out=str(v1),
                steps=1, batch_size=2, context=8, width=16, layers=1, heads=2,
                vocab_size=270, lr=1e-3, checkpoint_every=1, log_every=1, seed=53,
                resume=False, gpu_mode="one", checkpoint_reserve_mb=16,
            )
            first = train(args)
            self.assertFalse(first["optimizer_resumed"])
            original_checkpoint = (v1 / "checkpoint.pt").read_bytes()
            old_state = torch.load(v1 / "checkpoint.pt", map_location="cpu", weights_only=True)
            old_fingerprint = old_state["train_fingerprint"]

            # Add a new, synthetic, manually reviewed training example after v1.
            extra_text = "def triplo(valor):\n    return valor * 3\n" * 20
            (train_dir / "train_extra.txt").write_text(extra_text, encoding="utf-8")
            documents = [
                (path.name, path.read_text(encoding="utf-8"))
                for path in sorted(train_dir.glob("*.txt"))
            ]
            self._write_manifest(train_dir, documents, "project-treino", "repo-treino", "corpus")

            v2 = root / "runs" / "apollo-v002"
            v2.mkdir(parents=True)
            shutil.copy2(v1 / "checkpoint.pt", v2 / "checkpoint.pt")
            shutil.copy2(v1 / "tokenizer.json", v2 / "tokenizer.json")
            args.resume = True
            args.steps = 1
            with self.assertRaisesRegex(ValueError, "strict resume refused"):
                train(args)

            args.resume_data_policy = "update"
            with self.assertRaisesRegex(ValueError, "new --out directory"):
                train(args)

            args.out = str(v2)
            second = train(args)
            self.assertTrue(second["optimizer_resumed"])
            self.assertTrue(second["dataset_changed_on_resume"])
            self.assertEqual(second["resume_data_policy"], "update")
            self.assertEqual(len(second["data_revision_history"]), 1)
            self.assertEqual(second["data_revision_history"][0]["previous_train_fingerprint"], old_fingerprint)
            self.assertNotEqual(second["data_revision_history"][0]["train_fingerprint"], old_fingerprint)
            self.assertEqual(second["steps"], 2)
            new_state = torch.load(v2 / "checkpoint.pt", map_location="cpu", weights_only=True)
            self.assertEqual(new_state["data_revision_history"], second["data_revision_history"])
            self.assertEqual((v1 / "checkpoint.pt").read_bytes(), original_checkpoint)
            self.assertEqual(new_state["train_fingerprint"], second["data_revision_history"][-1]["train_fingerprint"])

    def test_training_parser_exposes_strict_default_and_opt_in_data_revision_policy(self):
        parser = build_parser()
        defaults = parser.parse_args([])
        self.assertEqual(defaults.resume_data_policy, "strict")
        updated = parser.parse_args(["--resume", "--resume-data-policy", "update"])
        self.assertTrue(updated.resume)
        self.assertEqual(updated.resume_data_policy, "update")

    def test_training_parser_exposes_explicit_resume_lr_policy(self):
        args = build_parser().parse_args(["--resume", "--lr", "0.002", "--resume-lr-policy", "requested"])
        self.assertEqual(args.resume_lr_policy, "requested")
        self.assertAlmostEqual(args.lr, 0.002)
        self.assertEqual(build_parser().parse_args([]).resume_lr_policy, "checkpoint")

    def test_checkpoint_space_guard_preserves_previous_checkpoint(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint.pt"
            checkpoint.write_bytes(b"previous-good-checkpoint")
            with patch("train.shutil.disk_usage", return_value=SimpleNamespace(free=10, total=100, used=90)):
                with self.assertRaisesRegex(OSError, "previous checkpoint was not changed"):
                    _safe_checkpoint_save({"step": 1}, checkpoint, estimated_bytes=100, reserve_bytes=100)
            self.assertEqual(checkpoint.read_bytes(), b"previous-good-checkpoint")


    def test_training_parser_accepts_primary_gpu_index(self):
        args = build_parser().parse_args(["--gpu-mode", "two", "--gpu-index", "1"])
        self.assertEqual(args.gpu_mode, "two")
        self.assertEqual(args.gpu_index, 1)


    def test_training_rejects_public_held_out_task_text_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            train_dir, val_dir = self._dataset(Path(temp))
            task_path = Path(__file__).resolve().parents[1] / "evaluation" / "code_tasks.jsonl"
            task = json.loads(task_path.read_text(encoding="utf-8").splitlines()[0])
            copied = task["prompt"] + "\n" + "\n".join(task["acceptance_criteria"])
            (train_dir / "train_b.txt").unlink()
            (train_dir / "train_a.txt").write_text(copied, encoding="utf-8")
            documents = [
                (item.name, item.read_text(encoding="utf-8"))
                for item in sorted(train_dir.glob("*.txt"))
            ]
            self._write_manifest(train_dir, documents, "project-treino", "repo-treino", "corpus")
            with self.assertRaisesRegex(ValueError, "held-out evaluation task"):
                validate_split(train_dir, val_dir)


    def test_dataset_loader_rejects_symlink_to_file_outside_authorized_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dataset"
            dataset.mkdir()
            outside = root / "outside.txt"
            outside.write_text("synthetic external content", encoding="utf-8")
            (dataset / "leak.txt").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symbolic-link"):
                load_texts(dataset)

    def test_dataset_loader_rejects_symlink_substitution_between_check_and_open(self):
        from unittest.mock import patch
        import os

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dataset"
            dataset.mkdir()
            victim = dataset / "victim.txt"
            victim.write_text("original synthetic in-root text", encoding="utf-8")
            outside = root / "outside.txt"
            outside.write_text("outside synthetic secret content", encoding="utf-8")
            original_open = os.open
            swapped = {"done": False}

            def swap_before_open(path, flags, *args, **kwargs):
                if path == "victim.txt" and kwargs.get("dir_fd") is not None and not swapped["done"]:
                    swapped["done"] = True
                    victim.unlink()
                    victim.symlink_to(outside)
                return original_open(path, flags, *args, **kwargs)

            with patch("train.os.open", side_effect=swap_before_open):
                with self.assertRaisesRegex(ValueError, "safe open"):
                    load_texts(dataset)
            self.assertTrue(swapped["done"])
            self.assertTrue(victim.is_symlink())
            self.assertEqual(outside.read_text(encoding="utf-8"), "outside synthetic secret content")

    def test_dataset_loader_rejects_symlink_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dataset"
            outside = root / "outside"
            dataset.mkdir()
            outside.mkdir()
            (outside / "outside.txt").write_text("synthetic external content", encoding="utf-8")
            (dataset / "linked-dir").symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symbolic-link directory"):
                load_texts(dataset)

    def test_learning_rate_rejects_nan_and_infinity(self):
        for value in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    _validate_learning_rate(value)

    def test_non_finite_loss_gradients_and_weights_are_rejected(self):
        import torch
        with self.assertRaisesRegex(FloatingPointError, "training loss"):
            _require_finite_tensor(torch.tensor(float("nan")), "training loss")
        model = torch.nn.Linear(2, 1)
        model.weight.grad = torch.full_like(model.weight, float("inf"))
        with self.assertRaisesRegex(FloatingPointError, "gradient"):
            _assert_finite_gradients(model)
        model.weight.grad = None
        model.bias.data.fill_(float("nan"))
        with self.assertRaisesRegex(FloatingPointError, "model weight"):
            _assert_finite_weights(model)

    def test_non_finite_checkpoint_is_refused_before_file_creation(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint.pt"
            with self.assertRaisesRegex(FloatingPointError, "checkpoint.model.weight"):
                _safe_checkpoint_save(
                    {"model": {"weight": torch.tensor([float("nan")])}},
                    checkpoint,
                    estimated_bytes=1024,
                    reserve_bytes=1,
                )
            self.assertFalse(checkpoint.exists())

    def test_perplexity_is_omitted_instead_of_saturated_above_limit(self):
        import math
        value, status, note = perplexity_from_mean_loss(20.0)
        self.assertEqual(status, "reported")
        self.assertAlmostEqual(value, math.exp(20.0))
        value, status, note = perplexity_from_mean_loss(21.0)
        self.assertIsNone(value)
        self.assertEqual(status, "not_reported_above_limit")
        self.assertIn("rather than saturated", note)
        with self.assertRaisesRegex(ValueError, "finite"):
            perplexity_from_mean_loss(float("inf"))

if __name__ == "__main__":
    unittest.main()
