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
                self.assertEqual(summary["initialization"], "random")
                self.assertFalse(summary["pretrained_weights"])
                self.assertIsNotNone(summary["metrics"])
                self.assertTrue(Path(summary.get("checkpoint_path", root / "runs" / "apollo-crlf-e2e" / "checkpoint.pt")).is_file()
                                if "checkpoint_path" in summary else (root / "runs" / "apollo-crlf-e2e" / "checkpoint.pt").is_file())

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


if __name__ == "__main__":
    unittest.main()
