import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import prepare_data
from apollo.dataset import validate_source
from train import train, validate_split


class FakeResponse:
    def __init__(self, body: bytes, url: str):
        self.body = body
        self.url = url
        self.headers = {"Content-Length": str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def geturl(self):
        return self.url

    def read(self, _limit=-1):
        return self.body


class FakeOpener:
    def __init__(self, bodies):
        self.bodies = bodies

    def open(self, request, timeout=20):
        del timeout
        return FakeResponse(self.bodies[request.full_url], request.full_url)


class PrepareDataEndToEndTests(unittest.TestCase):
    def _source(self, source_id, project, filename):
        return {
            "source_id": source_id,
            "project": project,
            "url": f"https://raw.githubusercontent.com/apollo-fixtures/{project}/revision/{filename}.py",
            "revision": "fixture-revision-1",
            "license": "MIT",
            "attribution": "Apollo IA synthetic test fixture, original authored content",
            "license_verified": True,
            "terms_reviewed": True,
            "robots_reviewed": True,
            "privacy_reviewed": True,
            "approved": True,
        }

    def _collect(self, sources_path, data_root, rows, bodies):
        sources_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        with (
            patch("apollo.dataset._respect_host_rate"),
            patch("apollo.dataset.check_robots", return_value=5.0),
            patch("apollo.dataset._open_opener", return_value=FakeOpener(bodies)),
        ):
            for row in rows:
                prepare_data.collect(sources_path, row["source_id"])

    def test_collect_refuses_symlinked_inbox_destination(self):
        import hashlib
        from apollo.dataset import MAX_BYTES

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inbox = root / "inbox"
            inbox.mkdir()
            row = self._source("collect-link", "collect-link-project", "candidate")
            content = b"def synthetic_collect():\n    return 42\n"
            digest = hashlib.sha256(content).hexdigest()
            destination = inbox / f"collect-link-{digest[:12]}.py.txt"
            outside = root / "outside.py"
            outside.write_text("sentinel", encoding="utf-8")
            try:
                destination.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            with (
                patch("apollo.dataset._respect_host_rate"),
                patch("apollo.dataset.check_robots", return_value=5.0),
                patch("apollo.dataset._open_opener", return_value=FakeOpener({row["url"]: content})),
            ):
                with self.assertRaises(OSError):
                    prepare_data.collect_one(row, inbox)
            self.assertEqual(outside.read_text(encoding="utf-8"), "sentinel")

    def test_collect_review_promote_crlf_and_validate_through_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            sources_path = root / "sources.jsonl"

            # Train file is deliberately CRLF. Validation is an independent project.
            train_bytes = (
                b"def soma_lista(valores):\r\n"
                b"    total = 0\r\n"
                b"    for valor in valores:\r\n"
                b"        total += valor\r\n"
                b"    return total\r\n"
            ) * 18
            validation_bytes = (
                b"class Dicionario:\n"
                b"    def __init__(self):\n"
                b"        self.registros = {}\n"
                b"    def inserir(self, chave, item):\n"
                b"        self.registros[chave] = item\n"
                b"    def procurar(self, chave):\n"
                b"        return self.registros.get(chave)\n"
            ) * 18
            train_row = self._source("aa-train", "synthetic-train-project", "train")
            validation_row = self._source("zz-validation", "synthetic-validation-project", "validation")
            bodies = {
                train_row["url"]: train_bytes,
                validation_row["url"]: validation_bytes,
            }

            with patch.object(prepare_data, "DATA", data_root):
                self._collect(sources_path, data_root, [train_row], bodies)
                with patch("builtins.input", return_value="t"):
                    with contextlib.redirect_stdout(io.StringIO()):
                        prepare_data.review()

                self._collect(sources_path, data_root, [validation_row], bodies)
                # The first inbox item was already promoted; skip it, then promote validation.
                with patch("builtins.input", side_effect=["", "v"]):
                    with contextlib.redirect_stdout(io.StringIO()):
                        prepare_data.review()

                train_dir = data_root / "corpus"
                validation_dir = data_root / "validation"
                train_files = sorted(train_dir.glob("*.txt"))
                validation_files = sorted(validation_dir.glob("*.txt"))
                self.assertEqual(len(train_files), 1)
                self.assertEqual(len(validation_files), 1)

                promoted_train = train_files[0].read_bytes()
                self.assertEqual(promoted_train, train_bytes)
                self.assertIn(b"\r\n", promoted_train)
                train_manifest = json.loads((train_dir / "manifest.jsonl").read_text(encoding="utf-8"))
                validation_manifest = json.loads((validation_dir / "manifest.jsonl").read_text(encoding="utf-8"))
                self.assertEqual(train_manifest["sha256"], hashlib.sha256(train_bytes).hexdigest())
                self.assertEqual(validation_manifest["sha256"], hashlib.sha256(validation_bytes).hexdigest())

                # This is the exact validator called by train(); also run one real CPU step.
                train_docs, validation_docs = validate_split(train_dir, validation_dir)
                self.assertEqual(train_docs[0][2], hashlib.sha256(train_bytes).hexdigest())
                self.assertIn("\r\n", train_docs[0][1])
                self.assertEqual(validation_docs[0][2], hashlib.sha256(validation_bytes).hexdigest())

                summary = train(SimpleNamespace(
                    data=str(train_dir),
                    validation_data=str(validation_dir),
                    out=str(root / "runs" / "apollo-crlf-e2e"),
                    steps=1,
                    batch_size=2,
                    context=8,
                    width=16,
                    layers=1,
                    heads=2,
                    vocab_size=270,
                    lr=1e-3,
                    checkpoint_every=1,
                    log_every=1,
                    seed=23,
                    resume=False,
                    gpu_mode="one",
                    checkpoint_reserve_mb=1,
                ))
                self.assertEqual(summary["steps"], 1)
                self.assertEqual(summary["initialization"], "random_from_scratch")
                self.assertEqual(summary["checkpoint_provenance"]["pretrained_weights"], False)
                self.assertFalse(summary["pretrained_weights"])
                self.assertIsNotNone(summary["metrics"])
                self.assertTrue(Path(summary.get("checkpoint_path", root / "runs" / "apollo-crlf-e2e" / "checkpoint.pt")).is_file()
                                if "checkpoint_path" in summary else (root / "runs" / "apollo-crlf-e2e" / "checkpoint.pt").is_file())

    def _write_approved_split(self, data_root, split, source_id, project, content):
        directory = data_root / split
        directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(content).hexdigest()
        filename = f"{source_id}-{digest[:12]}.txt"
        (directory / filename).write_bytes(content)
        row = dict(self._source(source_id, project, "approved"))
        row.update({
            "sha256": digest,
            "file": filename,
            "split": split,
            "human_reviewed": True,
        })
        (directory / "manifest.jsonl").write_text(
            json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return directory / filename

    def _write_inbox_candidate(self, data_root, source_id="synthetic-review", project="synthetic-review-project"):
        import json
        import hashlib
        from pathlib import Path

        inbox = data_root / "inbox"
        inbox.mkdir(parents=True, exist_ok=True)
        content = b"def synthetic_value():\n    return 42\n"
        row = self._source(source_id, project, "candidate")
        name = f"{source_id}-{hashlib.sha256(content).hexdigest()[:12]}.py.txt"
        candidate = inbox / name
        candidate.write_bytes(content)
        metadata = dict(row)
        metadata.update({
            "sha256": hashlib.sha256(content).hexdigest(),
            "inbox_file": name,
            "review_status": "pending_human_review",
        })
        candidate.with_suffix(candidate.suffix + ".json").write_text(
            json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
        )
        return candidate, content

    def test_review_refuses_preexisting_project_case_only_leak_between_manifests(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            self._write_approved_split(
                data_root, "corpus", "existing-train", "ApolloCode/SharedRepo",
                b"def existing_training_fixture(): return 8\n",
            )
            self._write_approved_split(
                data_root, "validation", "existing-validation", "apollocode/sharedrepo",
                b"def existing_validation_fixture(): return 9\n",
            )
            candidate, _content = self._write_inbox_candidate(
                data_root, "unrelated-candidate", "unrelated-project"
            )
            output = io.StringIO()
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch("builtins.input") as prompt,
                contextlib.redirect_stdout(output),
            ):
                prepare_data.review()

            prompt.assert_not_called()
            self.assertIn("existing manifests contain source/project identities", output.getvalue())
            self.assertTrue(candidate.is_file())

    def test_review_refuses_preexisting_identical_content_between_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            already_leaked = b"def same_existing_fixture(): return 31\n"
            self._write_approved_split(
                data_root, "corpus", "existing-train", "training-project",
                already_leaked,
            )
            self._write_approved_split(
                data_root, "validation", "existing-validation", "validation-project",
                already_leaked,
            )
            candidate, _content = self._write_inbox_candidate(
                data_root, "unrelated-candidate", "unrelated-project"
            )
            output = io.StringIO()
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch("builtins.input", return_value="t"),
                contextlib.redirect_stdout(output),
            ):
                prepare_data.review()

            self.assertIn("Existing training/validation directories already contain identical content", output.getvalue())
            self.assertEqual(
                len((data_root / "corpus" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()),
                1,
            )
            self.assertTrue(candidate.is_file())

    def test_review_rejects_project_id_case_variant_in_opposite_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            self._write_approved_split(
                data_root, "corpus", "existing-train", "ApolloCode/SharedRepo",
                b"def existing_training_fixture(): return 8\n",
            )
            candidate, _content = self._write_inbox_candidate(
                data_root, "candidate-validation", "apollocode/sharedrepo"
            )
            output = io.StringIO()
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch("builtins.input", return_value="v"),
                contextlib.redirect_stdout(output),
            ):
                prepare_data.review()

            self.assertIn("source_id/projeto já está no outro split", output.getvalue())
            self.assertFalse((data_root / "validation" / "manifest.jsonl").exists())
            self.assertTrue(candidate.is_file())

    def test_review_rejects_identical_content_already_in_opposite_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            candidate, content = self._write_inbox_candidate(
                data_root, "candidate-identical", "new-validation-project"
            )
            self._write_approved_split(
                data_root, "corpus", "existing-train", "different-training-project", content
            )
            output = io.StringIO()
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch("builtins.input", return_value="v"),
                contextlib.redirect_stdout(output),
            ):
                prepare_data.review()

            self.assertIn("Identical content", output.getvalue())
            self.assertIn("corpus", output.getvalue())
            self.assertFalse((data_root / "validation" / "manifest.jsonl").exists())
            self.assertFalse(candidate.parent.parent.joinpath("validation", candidate.name).exists())

    def test_recover_published_orphan_rejects_case_variant_project_from_other_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            existing = b"def already_validated_fixture(): return 11\n"
            self._write_approved_split(
                data_root, "validation", "existing-validation", "ApolloCode/RecoveryRepo", existing
            )
            inbox_file, content = self._write_inbox_candidate(
                data_root, "recover-case-variant", "apollocode/recoveryrepo"
            )
            corpus = data_root / "corpus"
            corpus.mkdir(parents=True)
            published = corpus / "recover-case-variant-orphan.txt"
            published.write_bytes(content)
            output = io.StringIO()
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch("builtins.input", return_value="s"),
                contextlib.redirect_stdout(output),
            ):
                recovered = prepare_data.recover_published_orphans(data_root)

            self.assertEqual(recovered, 0)
            self.assertIn("mesma fonte/projeto já aparece no outro split", output.getvalue())
            self.assertFalse((corpus / "manifest.jsonl").exists())
            self.assertTrue(published.is_file())
            self.assertTrue(inbox_file.is_file())

    def test_recover_published_orphan_rejects_identical_content_in_other_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            inbox_file, content = self._write_inbox_candidate(
                data_root, "recover-identical-content", "independent-recovery-project"
            )
            self._write_approved_split(
                data_root, "validation", "existing-validation", "different-validation-project", content
            )
            corpus = data_root / "corpus"
            corpus.mkdir(parents=True)
            published = corpus / "recover-identical-content-orphan.txt"
            published.write_bytes(content)
            output = io.StringIO()
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch("builtins.input", return_value="s"),
                contextlib.redirect_stdout(output),
            ):
                recovered = prepare_data.recover_published_orphans(data_root)

            self.assertEqual(recovered, 0)
            self.assertIn("identical content", output.getvalue().lower())
            self.assertFalse((corpus / "manifest.jsonl").exists())
            self.assertTrue(published.is_file())
            self.assertTrue(inbox_file.is_file())

    def test_review_refuses_candidate_symlink_without_reading_target(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            candidate, content = self._write_inbox_candidate(data_root)
            outside = root / "outside.py"
            outside.write_bytes(content)
            candidate.unlink()
            try:
                candidate.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            output = io.StringIO()
            with patch.object(prepare_data, "DATA", data_root), patch("builtins.input", return_value="t"):
                with contextlib.redirect_stdout(output):
                    prepare_data.review()
            self.assertIn("symlink", output.getvalue())
            self.assertFalse((data_root / "corpus" / "manifest.jsonl").exists())
            self.assertEqual(outside.read_bytes(), content)

    def test_review_refuses_metadata_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            candidate, _content = self._write_inbox_candidate(data_root)
            metadata_path = candidate.with_suffix(candidate.suffix + ".json")
            outside = root / "outside.json"
            outside.write_bytes(metadata_path.read_bytes())
            metadata_path.unlink()
            try:
                metadata_path.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            output = io.StringIO()
            with patch.object(prepare_data, "DATA", data_root):
                with contextlib.redirect_stdout(output):
                    prepare_data.review()
            self.assertIn("metadados são link simbólico", output.getvalue())
            self.assertFalse((data_root / "corpus" / "manifest.jsonl").exists())
            self.assertTrue(outside.is_file())

    def test_review_refuses_symlink_manifest_before_promoting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            candidate, _content = self._write_inbox_candidate(data_root)
            corpus = data_root / "corpus"
            corpus.mkdir()
            outside = root / "outside-manifest.jsonl"
            outside.write_text("", encoding="utf-8")
            manifest = corpus / "manifest.jsonl"
            try:
                manifest.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            output = io.StringIO()
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch("builtins.input") as prompt,
                contextlib.redirect_stdout(output),
            ):
                prepare_data.review()
                prompt.assert_not_called()
            self.assertIn("manifesto existente inválido/inseguro", output.getvalue())
            self.assertFalse((corpus / candidate.name).exists())
            self.assertEqual(outside.read_text(encoding="utf-8"), "")

    def test_review_refuses_preexisting_predictable_temporary_symlink(self):
        import apollo.safe_files as safe_files

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            candidate, content = self._write_inbox_candidate(data_root)
            digest = hashlib.sha256(content).hexdigest()
            destination = data_root / "corpus" / f"synthetic-review-{digest[:12]}.txt"
            temporary = destination.with_name(f".{destination.name}.apollo-fixed.tmp")
            outside = root / "sentinel"
            outside.write_text("untouched", encoding="utf-8")
            temporary.parent.mkdir(parents=True, exist_ok=True)
            try:
                temporary.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            output = io.StringIO()
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch.object(safe_files.secrets, "token_hex", return_value="fixed"),
                patch("builtins.input", return_value="t"),
                contextlib.redirect_stdout(output),
            ):
                prepare_data.review()
            self.assertIn("gravação segura não foi concluída", output.getvalue())
            self.assertFalse(destination.exists())
            self.assertFalse((destination.parent / "manifest.jsonl").exists())
            self.assertEqual(outside.read_text(encoding="utf-8"), "untouched")

    def test_review_refuses_incomplete_manifest_without_publishing_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            candidate, _content = self._write_inbox_candidate(data_root)
            corpus = data_root / "corpus"
            corpus.mkdir()
            manifest = corpus / "manifest.jsonl"
            original_manifest = b'{"source_id":"incomplete"}'
            manifest.write_bytes(original_manifest)
            output = io.StringIO()
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch("builtins.input", return_value="t"),
                contextlib.redirect_stdout(output),
            ):
                prepare_data.review()
            self.assertIn("Manifesto termina em registro incompleto", output.getvalue())
            self.assertEqual(manifest.read_bytes(), original_manifest)
            self.assertFalse((corpus / candidate.name).exists())

    def test_review_rejects_hash_divergence_after_collection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            sources_path = root / "sources.jsonl"
            row = self._source("tampered-source", "tampered-project", "tampered")
            original = b"def original():\r\n    return 'coletado'\r\n"
            with patch.object(prepare_data, "DATA", data_root):
                self._collect(sources_path, data_root, [row], {row["url"]: original})
                inbox_file = next((data_root / "inbox").glob("*.txt"))
                inbox_file.write_bytes(original + b"# altered after collection\r\n")
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    prepare_data.review()
                self.assertIn("hash do arquivo não corresponde", output.getvalue())
                self.assertFalse((data_root / "corpus" / "manifest.jsonl").exists())
                self.assertFalse((data_root / "validation" / "manifest.jsonl").exists())


    def test_recover_inbox_content_without_sidecar_requires_later_human_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            sources_path = root / "sources.jsonl"
            row = self._source("recover-inbox", "recover-inbox-project", "candidate")
            content = b"def recover_fixture():\n    return 17\n"
            with patch.object(prepare_data, "DATA", data_root):
                self._collect(sources_path, data_root, [row], {row["url"]: content})
            inbox_file = next((data_root / "inbox").glob("*.txt"))
            sidecar = inbox_file.with_suffix(inbox_file.suffix + ".json")
            sidecar.unlink()

            output = io.StringIO()
            with patch.object(prepare_data, "DATA", data_root), contextlib.redirect_stdout(output):
                recovered = prepare_data.recover_inbox_orphans(sources_path, data_root / "inbox")

            self.assertEqual(recovered, 1)
            rebuilt = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertTrue(rebuilt["recovered_after_interruption"])
            self.assertEqual(rebuilt["review_status"], "pending_human_review")
            self.assertFalse((data_root / "corpus" / "manifest.jsonl").exists())
            self.assertIn("pendente de revisão humana", output.getvalue())

    def test_recover_published_file_without_manifest_requires_explicit_confirmation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            inbox_file, content = self._write_inbox_candidate(data_root, "recover-published", "recover-published-project")
            digest = hashlib.sha256(content).hexdigest()
            corpus = data_root / "corpus"
            corpus.mkdir(parents=True)
            published = corpus / f"recover-published-{digest[:12]}.txt"
            published.write_bytes(content)
            output = io.StringIO()
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch("builtins.input", return_value="s"),
                contextlib.redirect_stdout(output),
            ):
                recovered = prepare_data.recover_published_orphans(data_root)
                rows = prepare_data.approved_source_ids()

            self.assertEqual(recovered, 1)
            self.assertEqual(rows[("recover-published", "recover-published-project")], "corpus")
            record = json.loads((corpus / "manifest.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(record["file"], published.name)
            self.assertTrue(record["human_reviewed"])
            self.assertTrue(record["recovered_after_interruption"])
            self.assertIn("revisão humana registrada", output.getvalue())

    def test_recover_published_orphan_without_matching_inbox_provenance_stays_blocked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            corpus = data_root / "corpus"
            corpus.mkdir(parents=True)
            published = corpus / "orphan-123456789abc.txt"
            published.write_bytes(b"synthetic content without sidecar")
            with patch.object(prepare_data, "DATA", data_root), contextlib.redirect_stdout(io.StringIO()):
                recovered = prepare_data.recover_published_orphans(data_root)
            self.assertEqual(recovered, 0)
            self.assertFalse((corpus / "manifest.jsonl").exists())
            self.assertTrue(published.is_file())

    def test_review_rejects_manifest_records_with_wrong_json_shape_and_reports_line(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            self._write_inbox_candidate(data_root)
            corpus = data_root / "corpus"
            corpus.mkdir(parents=True)
            manifest = corpus / "manifest.jsonl"
            manifest.write_text("[]\n", encoding="utf-8")
            output = io.StringIO()
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch("builtins.input") as prompt,
                contextlib.redirect_stdout(output),
            ):
                prepare_data.review()
            prompt.assert_not_called()
            self.assertIn("Manifest line 1: each record must be a JSON object", output.getvalue())
            self.assertFalse((corpus / "manifest.jsonl").read_text(encoding="utf-8") == "")

    def test_review_can_delete_a_pending_example_and_its_sidecar(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data_root = root / "data"
            candidate, _content = self._write_inbox_candidate(data_root)
            sidecar = candidate.with_suffix(candidate.suffix + ".json")
            with (
                patch.object(prepare_data, "DATA", data_root),
                patch("builtins.input", return_value="d"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                prepare_data.review()
            self.assertFalse(candidate.exists())
            self.assertFalse(sidecar.exists())



if __name__ == "__main__":
    unittest.main()
