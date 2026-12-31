import hashlib
import json
import unittest
from pathlib import Path

from apollo.dataset import risk_findings
from train import _evaluation_overlap_candidates


ROOT = Path(__file__).resolve().parents[1]


class StudioCurriculumV2Tests(unittest.TestCase):
    def test_fundamentals_task_is_independent_and_excluded_from_corpus(self):
        task_path = ROOT / "evaluation" / "fundamentals_tasks.jsonl"
        rows = [json.loads(line) for line in task_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["split"], "evaluation")
        self.assertIn("Núcleo Orbital", row["prompt"])
        self.assertNotIn("Flappy Bird", row["prompt"])
        self.assertTrue(row["acceptance_criteria"])

    def test_all_curriculum_documents_pass_the_privacy_heuristic(self):
        curriculum = ROOT / "studio_curriculum"
        for split in ("train", "validation"):
            for role in ("programming", "visual", "storyboard"):
                path = curriculum / split / f"{role}.txt"
                findings = risk_findings(path.read_text(encoding="utf-8"))
                self.assertEqual(findings, [], msg=f"{path}: {findings}")

    def test_trainer_flags_fundamentals_prompt_if_accidentally_added_to_training(self):
        task_path = ROOT / "evaluation" / "fundamentals_tasks.jsonl"
        row = json.loads(task_path.read_text(encoding="utf-8").splitlines()[0])
        content = " ".join([row["prompt"]] + [str(item) for item in row["acceptance_criteria"]])
        candidate = [("accidental-leak.txt", content, hashlib.sha256(content.encode("utf-8")).hexdigest())]
        matches = _evaluation_overlap_candidates(candidate)
        self.assertTrue(any(match[0] == "accidental-leak.txt" and match[1] == row["task_id"] for match in matches))


if __name__ == "__main__":
    unittest.main()
