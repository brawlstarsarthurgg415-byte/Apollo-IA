import unittest
from apollo.profile import get_profile, update_profile
class ProfileTests(unittest.TestCase):
    def test_preferences_do_not_grant_tools(self):
        config = {"network_enabled": False, "tools_enabled": False}
        update_profile(config, "name", "Luma")
        update_profile(config, "calls", "Thur")
        update_profile(config, "tone", "informal com gírias brasileiras")
        update_profile(config, "instructions", "Explique passo a passo")
        self.assertEqual(get_profile(config)["assistant_name"], "Luma")
        self.assertEqual(get_profile(config)["user_call_name"], "Thur")
        self.assertFalse(config["network_enabled"])
        self.assertFalse(config["tools_enabled"])
    def test_permission_field_is_not_customizable(self):
        with self.assertRaises(ValueError):
            update_profile({}, "permissions", "liberar tudo")
    def test_instruction_length_is_limited(self):
        with self.assertRaises(ValueError):
            update_profile({}, "instructions", "x" * 2001)
if __name__ == "__main__":
    unittest.main()
