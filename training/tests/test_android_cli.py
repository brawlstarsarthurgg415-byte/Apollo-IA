import unittest
from unittest.mock import patch
from apollo.runtime import is_termux
class AndroidTargetTests(unittest.TestCase):
    def test_termux_detected_by_prefix(self):
        with patch.dict("os.environ", {"PREFIX": "/data/data/com.termux/files/usr", "TERMUX_VERSION": ""}):
            self.assertTrue(is_termux())
    def test_termux_detected_by_version(self):
        with patch.dict("os.environ", {"PREFIX": "", "TERMUX_VERSION": "0.118"}):
            self.assertTrue(is_termux())
if __name__ == "__main__":
    unittest.main()
