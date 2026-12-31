import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from apollo.dataset import read_approved_manifest
from apollo.learning import LocalMemoryStore, TrainingExampleStore


class LocalMemoryTests(unittest.TestCase):
    def test_memory_is_explicit_private_retrieval_and_can_be_deleted(self):
        with tempfile.TemporaryDirectory() as temp:
            store = LocalMemoryStore(Path(temp))
            item = store.add("Apollo deve preferir exemplos pequenos e explicar pressupostos.")
            self.assertEqual(len(store.list()), 1)
            self.assertEqual(store.search("exemplos pequenos"), [item])
            self.assertEqual((Path(temp) / "memory.json").stat().st_mode & 0o777, 0o600)
            self.assertTrue(store.delete(item["id"]))
            self.assertEqual(store.list(), [])

    def test_memory_refuses_personal_data_and_secrets(self):
        with tempfile.TemporaryDirectory() as temp:
            store = LocalMemoryStore(Path(temp))
            with self.assertRaisesRegex(ValueError, "personal data or secret"):
                store.add("Contato de teste: pessoa@example.com")
            with self.assertRaisesRegex(ValueError, "personal data or secret"):
                store.add("API_KEY = " + "s" * 28)
            self.assertEqual(store.list(), [])

    def test_memory_refuses_symlinked_state_directory_without_changing_target_permissions(self):
        import os

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            outside = root / "outside"
            outside.mkdir()
            sentinel = outside / "sentinel.txt"
            sentinel.write_text("untouched", encoding="utf-8")
            before_mode = outside.stat().st_mode & 0o777
            link = root / "memory-home"
            try:
                link.symlink_to(outside, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            with self.assertRaises(OSError):
                LocalMemoryStore(link)
            self.assertEqual(outside.stat().st_mode & 0o777, before_mode)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "untouched")
            self.assertFalse((outside / "memory.json").exists())

    def test_memory_does_not_capture_chat_automatically(self):
        with tempfile.TemporaryDirectory() as temp:
            memory = LocalMemoryStore(Path(temp))
            # The store exposes only explicit add(); reading/listing never imports
            # shell history or any other conversation source.
            self.assertEqual(memory.list(), [])
            self.assertEqual(memory.search("Apollo tarefa"), [])


class TrainingExampleCurationTests(unittest.TestCase):
    def _add(self, store, text="def soma(a, b):\n    return a + b\n", project_id="apollo-code/test-suite"):
        return store.add(
            text,
            source="Exemplo sintético escrito especificamente para ensinar Apollo",
            author="Autoria própria confirmada em fixture sintética",
            license_name="MIT",
            project_id=project_id,
        )

    def test_stable_project_id_keeps_all_examples_from_one_project_in_one_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = TrainingExampleStore(root / "home")
            project_id = "ApolloCode/BlockTech"
            first = self._add(store, "def soma(a, b): return a + b", project_id)
            second = self._add(store, "def dobro(value): return value * 2", project_id)
            third = self._add(store, "def triplo(value): return value * 3", project_id.lower())
            for item in (first, second, third):
                store.approve(item["id"])
            one = store.export_approved(first["id"], root / "data", "corpus")
            two = store.export_approved(second["id"], root / "data", "corpus")
            self.assertEqual(one["status"], "exported")
            self.assertEqual(two["status"], "exported")
            rows = read_approved_manifest(root / "data" / "corpus" / "manifest.jsonl", "corpus")
            self.assertEqual({row["project"] for row in rows}, {"apollocode/blocktech"})
            with self.assertRaisesRegex(ValueError, "examples from one project cannot enter both"):
                store.export_approved(third["id"], root / "data", "validation")
            self.assertFalse((root / "data" / "validation").exists())

    def test_project_id_is_required_and_must_be_a_stable_identifier(self):
        with tempfile.TemporaryDirectory() as temp:
            store = TrainingExampleStore(Path(temp))
            with self.assertRaises(TypeError):
                store.add("synthetic example", source="synthetic", author="fixture", license_name="MIT")
            with self.assertRaisesRegex(ValueError, "stable project ID"):
                store.add(
                    "synthetic example", source="synthetic", author="fixture",
                    license_name="MIT", project_id="project name with spaces",
                )
            self.assertEqual(store.list(), [])

    def test_export_refuses_identical_content_in_the_opposite_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = TrainingExampleStore(root / "home")
            payload = "def mesma_funcao(value): return value + 7"
            train_example = self._add(store, payload, "apollo-code/project-train")
            validation_example = self._add(store, payload, "apollo-code/project-validation")
            store.approve(train_example["id"])
            store.approve(validation_example["id"])
            store.export_approved(train_example["id"], root / "data", "corpus")
            with self.assertRaisesRegex(ValueError, "Identical content already exists in corpus"):
                store.export_approved(validation_example["id"], root / "data", "validation")
            self.assertFalse((root / "data" / "validation").exists())

    def test_example_must_be_approved_before_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = TrainingExampleStore(root / "home")
            item = self._add(store)
            with self.assertRaisesRegex(ValueError, "explicitly reviewed and approved"):
                store.export_approved(item["id"], root / "data", "corpus")
            self.assertFalse((root / "data" / "corpus").exists())

    def test_pending_example_can_be_revised_approved_and_exported_to_chosen_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = TrainingExampleStore(root / "home")
            item = self._add(store)
            edited = store.revise(item["id"], "def soma(a, b):\n    return int(a) + int(b)\n")
            self.assertEqual(edited["status"], "pending_review")
            self.assertEqual(edited["revisions"], 1)
            approved = store.approve(item["id"])
            self.assertEqual(approved["status"], "approved")
            self.assertTrue(approved["authorship_reviewed"])
            with self.assertRaisesRegex(ValueError, "Only pending examples can be revised"):
                store.revise(item["id"], "replacement")
            result = store.export_approved(item["id"], root / "data", "corpus")
            self.assertEqual(result["status"], "exported")
            manifest = read_approved_manifest(root / "data" / "corpus" / "manifest.jsonl", "corpus")
            self.assertEqual(len(manifest), 1)
            row = manifest[0]
            self.assertEqual(row["origin_type"], "user_provided")
            self.assertTrue(row["origin_reviewed"])
            self.assertEqual(row["split"], "corpus")
            payload = (root / "data" / "corpus" / row["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), row["sha256"])
            self.assertEqual(store.export_approved(item["id"], root / "data", "corpus")["status"], "already_exported")
            self.assertTrue(store.delete(item["id"], data_root=root / "data"))
            self.assertFalse((root / "data" / "corpus" / row["file"]).exists())
            self.assertEqual(read_approved_manifest(root / "data" / "corpus" / "manifest.jsonl", "corpus"), [])
            self.assertEqual(store.list(), [])

    def test_training_example_can_be_deleted_before_approval(self):
        with tempfile.TemporaryDirectory() as temp:
            store = TrainingExampleStore(Path(temp))
            item = self._add(store)
            self.assertTrue(store.delete(item["id"]))
            self.assertEqual(store.list(), [])

    def test_training_example_rejects_unknown_license_and_private_data(self):
        with tempfile.TemporaryDirectory() as temp:
            store = TrainingExampleStore(Path(temp))
            with self.assertRaisesRegex(ValueError, "allowlist"):
                store.add("synthetic text", source="local", author="author", license_name="Unknown", project_id="apollo-code/tests")
            with self.assertRaisesRegex(ValueError, "personal data or secret"):
                store.add(
                    "api_key = " + "x" * 30,
                    source="local", author="author", license_name="MIT", project_id="apollo-code/tests",
                )
            self.assertEqual(store.list(), [])

    def test_delete_refuses_to_remove_a_tampered_export_or_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = TrainingExampleStore(root / "home")
            item = self._add(store)
            store.approve(item["id"])
            result = store.export_approved(item["id"], root / "data", "corpus")
            path = root / "data" / "corpus" / result["file"]
            path.write_text("tampered synthetic content", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Dataset file hash differs"):
                store.delete(item["id"], data_root=root / "data")
            self.assertTrue(path.exists())
            rows = read_approved_manifest(root / "data" / "corpus" / "manifest.jsonl", "corpus")
            self.assertEqual(len(rows), 1)
            self.assertEqual(store.get(item["id"])["status"], "approved")

    def test_delete_recovers_and_removes_an_interrupted_export_without_manifest_or_queue_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = TrainingExampleStore(root / "home")
            item = self._add(store)
            store.approve(item["id"])
            payload = item["text"].encode("utf-8")
            digest = hashlib.sha256(payload).hexdigest()
            data_root = root / "data"
            target = data_root / "corpus"
            target.mkdir(parents=True)
            orphan = target / f"user-{item['id']}-{digest[:12]}.txt"
            orphan.write_bytes(payload)

            self.assertTrue(store.delete(item["id"], data_root=data_root))
            self.assertFalse(orphan.exists())
            self.assertFalse((target / "manifest.jsonl").exists())
            self.assertEqual(store.list(), [])

    def test_delete_recovers_manifest_export_when_queue_marker_was_not_saved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = TrainingExampleStore(root / "home")
            item = self._add(store)
            store.approve(item["id"])
            data_root = root / "data"
            result = store.export_approved(item["id"], data_root, "corpus")
            state = json.loads(store.path.read_text(encoding="utf-8"))
            state["examples"][0].pop("exported_to", None)
            store.path.write_text(json.dumps(state), encoding="utf-8")
            target_file = data_root / "corpus" / result["file"]

            self.assertTrue(store.delete(item["id"], data_root=data_root))
            self.assertFalse(target_file.exists())
            self.assertEqual(read_approved_manifest(data_root / "corpus" / "manifest.jsonl", "corpus"), [])
            self.assertEqual(store.list(), [])

    def test_export_refuses_a_corrupt_or_incomplete_existing_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = TrainingExampleStore(root / "home")
            item = self._add(store)
            store.approve(item["id"])
            target = root / "data" / "corpus"
            target.mkdir(parents=True)
            (target / "manifest.jsonl").write_bytes(b'{"incomplete": true}')
            with self.assertRaisesRegex(ValueError, "incomplete record"):
                store.export_approved(item["id"], root / "data", "corpus")
            self.assertEqual(list(target.glob("*.txt")), [])


if __name__ == "__main__":
    unittest.main()
