import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from apollo.dataset import read_approved_manifest, risk_findings, validate_source


class DatasetPolicyTests(unittest.TestCase):
    def test_unreviewed_sources_are_rejected(self):
        row = {
            "source_id":"example","project":"example","url":"https://raw.githubusercontent.com/a/b/main/x.py",
            "revision":"abc123","license":"MIT","attribution":"Copyright holder",
            "license_verified":True,"terms_reviewed":True,"robots_reviewed":True,
            "privacy_reviewed":True,"approved":False,
        }
        with self.assertRaisesRegex(ValueError,"approved"):
            validate_source(row)

    def test_only_reviewed_https_allowlisted_code_files_are_accepted(self):
        row = {
            "source_id":"example","project":"example","url":"https://raw.githubusercontent.com/a/b/main/x.py",
            "revision":"abc123","license":"MIT","attribution":"Copyright holder",
            "license_verified":True,"terms_reviewed":True,"robots_reviewed":True,
            "privacy_reviewed":True,"approved":True,
        }
        self.assertEqual(validate_source(row)[0],"raw.githubusercontent.com")
        row["url"]="https://example.com/x.py"
        with self.assertRaises(ValueError):
            validate_source(row)

    def test_secret_screening_covers_common_env_json_yaml_and_token_formats(self):
        samples = {
            "generic_secret": [
                "export OPENAI_API_KEY=" + "s" * 28,
                '{"client_secret": "' + "c" * 28 + '"}',
                "SUPABASE_SERVICE_ROLE_KEY: " + "r" * 28,
                "password = " + "p" * 28,
                "auth_token: " + "t" * 28,
            ],
            "aws_secret_key": ["aws_secret_access_key=" + "A" * 40],
            "gitlab_token": ["glpat-" + "g" * 26],
            "slack_token": ["xoxb-" + "x" * 32],
            "npm_token": ["npm_" + "n" * 36],
            "github_fine_grained_token": ["github_pat_" + "g" * 35],
            "openai_api_key": ["sk-proj-" + "o" * 36],
            "stripe_secret_key": ["sk_live_" + "s" * 32],
            "huggingface_token": ["hf_" + "h" * 32],
            "pypi_token": ["pypi-" + "p" * 55],
            "telegram_bot_token": ["123456789:" + "t" * 35],
            "discord_bot_token": ["M" + "d" * 24 + "." + "e" * 6 + "." + "f" * 28],
            "google_api_key": ["AIza" + "K" * 35],
            "bearer_token": ["Authorization: Bearer " + "b" * 32],
            "database_url_credentials": ["postgresql://apollo:" + "d" * 16 + "@db.example.invalid/app"],
            "jwt": ["eyJ" + "a" * 12 + "." + "b" * 12 + "." + "c" * 12],
            "private_key": ["-----BEGIN OPENSSH PRIVATE KEY-----"],
        }
        for expected, values in samples.items():
            for sample in values:
                with self.subTest(expected=expected, sample=sample[:40]):
                    self.assertIn(expected, risk_findings(sample))

    def test_isolated_tokens_return_only_secret_categories_not_values(self):
        samples = {
            "github_fine_grained_token": "github_pat_" + "g" * 35,
            "openai_api_key": "sk-proj-" + "o" * 36,
            "stripe_secret_key": "sk_live_" + "s" * 32,
            "huggingface_token": "hf_" + "h" * 32,
            "pypi_token": "pypi-" + "p" * 55,
            "telegram_bot_token": "123456789:" + "t" * 35,
        }
        for expected, token in samples.items():
            findings = risk_findings(token)
            self.assertIn(expected, findings)
            self.assertNotIn(token, repr(findings))

    def test_project_authored_curriculum_requires_pinned_source_and_license_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "training/studio_curriculum/train/programming.txt"
            license_path = root / "training/studio_curriculum/LICENSE"
            split = root / "training/data/corpus"
            split.mkdir(parents=True)
            source.parent.mkdir(parents=True)
            source_bytes = b"Original Apollo project-authored WebGL lesson.\n"
            license_bytes = (
                b"MIT License\nPermission is hereby granted, free of charge, to any person obtaining a copy\n"
                b"THE SOFTWARE IS PROVIDED AS IS\n"
            )
            source.write_bytes(source_bytes)
            license_path.write_bytes(license_bytes)
            digest = hashlib.sha256(source_bytes).hexdigest()
            license_digest = hashlib.sha256(license_bytes).hexdigest()
            row = {
                "source_id": "studio-curriculum-test",
                "project": "studio-curriculum-test-project",
                "split": "corpus",
                "license": "MIT",
                "attribution": "Original Apollo first-party fixture.",
                "url": "apollo-project://training/studio_curriculum/train/programming.txt",
                "revision": "a" * 40,
                "sha256": digest,
                "file": "programming.txt",
                "human_reviewed": False,
                "origin_type": "project_authored",
                "source_path": "training/studio_curriculum/train/programming.txt",
                "license_path": "training/studio_curriculum/LICENSE",
                "license_sha256": license_digest,
                "authorship": "Original first-party lesson; no external material.",
                "approval_basis": "Explicit maintainer request dated 2026-12-30 to prepare and train original Apollo Studio curriculum.",
                "origin_revision": "a" * 40,
                "maintainer_scope_approved": True,
                "license_verified": True,
                "origin_verified": True,
                "privacy_scan_status": "passed",
            }
            (split / "programming.txt").write_bytes(source_bytes)
            (split / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            self.assertEqual(len(read_approved_manifest(split / "manifest.jsonl", "corpus")), 1)

            row["license_sha256"] = "0" * 64
            (split / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "MIT license file hash mismatch"):
                read_approved_manifest(split / "manifest.jsonl", "corpus")

    def test_project_authored_curriculum_does_not_claim_human_review(self):
        from apollo.dataset import validate_manifest_record
        row = {
            "source_id": "studio-test", "project": "studio-project", "split": "corpus",
            "license": "MIT", "attribution": "Original first-party fixture.",
            "url": "apollo-project://training/studio_curriculum/train/programming.txt",
            "revision": "b" * 40, "sha256": "a" * 64, "file": "programming.txt",
            "human_reviewed": True, "origin_type": "project_authored",
            "source_path": "training/studio_curriculum/train/programming.txt",
            "license_path": "training/studio_curriculum/LICENSE",
            "license_sha256": "b" * 64, "authorship": "Original first-party fixture.",
            "approval_basis": "Explicit maintainer request dated 2026-12-30 to prepare and train original Apollo Studio curriculum.",
            "origin_revision": "b" * 40, "maintainer_scope_approved": True,
            "license_verified": True, "origin_verified": True, "privacy_scan_status": "passed",
        }
        with self.assertRaisesRegex(ValueError, "human_reviewed=false"):
            validate_manifest_record(row, "corpus")

    def test_project_authored_curriculum_requires_pinned_source_and_license_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "training/studio_curriculum/train/programming.txt"
            license_path = root / "training/studio_curriculum/LICENSE"
            split = root / "training/data/corpus"
            split.mkdir(parents=True)
            source.parent.mkdir(parents=True)
            source_bytes = b"Original Apollo project-authored WebGL lesson.\n"
            license_bytes = (
                b"MIT License\nPermission is hereby granted, free of charge, to any person obtaining a copy\n"
                b"THE SOFTWARE IS PROVIDED AS IS\n"
            )
            source.write_bytes(source_bytes)
            license_path.write_bytes(license_bytes)
            digest = hashlib.sha256(source_bytes).hexdigest()
            license_digest = hashlib.sha256(license_bytes).hexdigest()
            row = {
                "source_id": "studio-curriculum-test",
                "project": "studio-curriculum-test-project",
                "split": "corpus",
                "license": "MIT",
                "attribution": "Original Apollo first-party fixture.",
                "url": "apollo-project://training/studio_curriculum/train/programming.txt",
                "revision": "a" * 40,
                "sha256": digest,
                "file": "programming.txt",
                "human_reviewed": False,
                "origin_type": "project_authored",
                "source_path": "training/studio_curriculum/train/programming.txt",
                "license_path": "training/studio_curriculum/LICENSE",
                "license_sha256": license_digest,
                "authorship": "Original first-party lesson; no external material.",
                "approval_basis": "Explicit maintainer request dated 2026-12-30 to prepare and train original Apollo Studio curriculum.",
                "origin_revision": "a" * 40,
                "maintainer_scope_approved": True,
                "license_verified": True,
                "origin_verified": True,
                "privacy_scan_status": "passed",
            }
            (split / "programming.txt").write_bytes(source_bytes)
            (split / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            self.assertEqual(len(read_approved_manifest(split / "manifest.jsonl", "corpus")), 1)

            row["license_sha256"] = "0" * 64
            (split / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "MIT license file hash mismatch"):
                read_approved_manifest(split / "manifest.jsonl", "corpus")

    def test_project_authored_curriculum_does_not_claim_human_review(self):
        from apollo.dataset import validate_manifest_record
        row = {
            "source_id": "studio-test", "project": "studio-project", "split": "corpus",
            "license": "MIT", "attribution": "Original first-party fixture.",
            "url": "apollo-project://training/studio_curriculum/train/programming.txt",
            "revision": "b" * 40, "sha256": "a" * 64, "file": "programming.txt",
            "human_reviewed": True, "origin_type": "project_authored",
            "source_path": "training/studio_curriculum/train/programming.txt",
            "license_path": "training/studio_curriculum/LICENSE",
            "license_sha256": "b" * 64, "authorship": "Original first-party fixture.",
            "approval_basis": "Explicit maintainer request dated 2026-12-30 to prepare and train original Apollo Studio curriculum.",
            "origin_revision": "b" * 40, "maintainer_scope_approved": True,
            "license_verified": True, "origin_verified": True, "privacy_scan_status": "passed",
        }
        with self.assertRaisesRegex(ValueError, "human_reviewed=false"):
            validate_manifest_record(row, "corpus")

    def test_secret_screening_is_a_heuristic_and_plain_public_text_is_not_flagged(self):
        self.assertEqual(risk_findings("def add(a, b): return a + b"), [])

    def test_secrets_and_personal_data_markers_are_flagged(self):
        self.assertIn("github_token",risk_findings("token = ghp_123456789012345678901234567890"))
        self.assertIn("email_address",risk_findings("contact: person@example.com"))


if __name__ == "__main__":
    unittest.main()
