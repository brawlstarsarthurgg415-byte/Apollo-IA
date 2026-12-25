import unittest
from apollo.dataset import risk_findings, validate_source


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

    def test_secrets_and_personal_data_markers_are_flagged(self):
        self.assertIn("github_token",risk_findings("token = ghp_123456789012345678901234567890"))
        self.assertIn("email_address",risk_findings("contact: person@example.com"))


if __name__ == "__main__":
    unittest.main()
