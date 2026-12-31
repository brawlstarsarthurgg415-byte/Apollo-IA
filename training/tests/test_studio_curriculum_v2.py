import hashlib
import json
import unittest
from pathlib import Path

from apollo.dataset import risk_findings
from apollo.tokenizer import ByteBPETokenizer
from prepare_studio_curriculum import REFERENCE_SOURCES, SPLITS
from train import _evaluation_overlap_candidates


ROOT = Path(__file__).resolve().parents[1]


class StudioCurriculumV3Tests(unittest.TestCase):
    def test_training_and_validation_have_distinct_projects(self):
        self.assertGreaterEqual(len(SPLITS["corpus"]), 9)
        self.assertGreaterEqual(len(SPLITS["validation"]), 9)
        train_projects = {row[2] for row in SPLITS["corpus"]}
        validation_projects = {row[2] for row in SPLITS["validation"]}
        self.assertEqual(len(train_projects), len(SPLITS["corpus"]))
        self.assertEqual(len(validation_projects), len(SPLITS["validation"]))
        self.assertFalse(train_projects & validation_projects)

    def test_every_curriculum_file_passes_privacy_heuristic(self):
        curriculum = ROOT / "studio_curriculum"
        for split, entries in (("train", SPLITS["corpus"]), ("validation", SPLITS["validation"])):
            for filename, _source_id, _project in entries:
                path = curriculum / split / filename
                self.assertTrue(path.is_file(), str(path))
                self.assertEqual(risk_findings(path.read_text(encoding="utf-8")), [], msg=str(path))

    def test_every_validation_document_has_full_768_token_context(self):
        curriculum = ROOT / "studio_curriculum"
        train_texts = [
            (curriculum / "train" / filename).read_text(encoding="utf-8")
            for filename, _source_id, _project in SPLITS["corpus"]
        ]
        tokenizer = ByteBPETokenizer.train(train_texts, vocab_size=1024)
        short = []
        for split, entries in (("train", SPLITS["corpus"]), ("validation", SPLITS["validation"])):
            for filename, _source_id, _project in entries:
                text = (curriculum / split / filename).read_text(encoding="utf-8")
                count = len(tokenizer.encode(text, add_special_tokens=False))
                if count < 769:
                    short.append(f"{split}/{filename}={count}")
        self.assertEqual(short, [], msg="Every project must contribute a complete context window: " + ", ".join(short))

    def test_final_task_prompts_do_not_overlap_any_training_or_validation_document(self):
        curriculum = ROOT / "studio_curriculum"
        documents = []
        for split, entries in (("train", SPLITS["corpus"]), ("validation", SPLITS["validation"])):
            for filename, _source_id, _project in entries:
                path = curriculum / split / filename
                raw = path.read_bytes()
                documents.append((filename, raw.decode("utf-8"), hashlib.sha256(raw).hexdigest()))
        matches = _evaluation_overlap_candidates(documents)
        self.assertEqual(matches, [], msg=f"Final evaluation prompt overlap detected: {matches}")

    def test_reference_mit_licenses_match_pinned_hashes(self):
        for source in REFERENCE_SOURCES:
            path = ROOT / "studio_curriculum" / "THIRD_PARTY_LICENSES" / Path(source["license_path"]).name
            data = path.read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), source["license_sha256"])
            text = data.decode("utf-8")
            self.assertIn(source["copyright_marker"], text)
            self.assertIn("Permission is hereby granted", text)
            self.assertIn("THE SOFTWARE IS PROVIDED", text)

    def test_final_tasks_are_flagged_if_leaked_into_training(self):
        for name in ("fundamentals_tasks.jsonl", "studio_tasks.jsonl", "code_tasks.jsonl"):
            path = ROOT / "evaluation" / name
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                self.assertEqual(row["split"], "evaluation")
                content = " ".join([row.get("prompt", "")] + [str(x) for x in row.get("acceptance_criteria", [])])
                candidate = [("accidental-leak.txt", content, hashlib.sha256(content.encode("utf-8")).hexdigest())]
                matches = _evaluation_overlap_candidates(candidate)
                self.assertTrue(any(match[0] == "accidental-leak.txt" and match[1] == row["task_id"] for match in matches))


if __name__ == "__main__":
    unittest.main()
