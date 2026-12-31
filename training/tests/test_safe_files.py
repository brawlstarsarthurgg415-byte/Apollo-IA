import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import apollo.safe_files as safe_files


class SafeFileTests(unittest.TestCase):
    def test_refuses_symlink_reads_and_writes_without_touching_target(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            outside = root / "outside"
            outside.write_text("sentinel", encoding="utf-8")
            link = root / "linked"
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            with self.assertRaises(OSError):
                safe_files.read_regular_file(link, 1024)
            with self.assertRaises(OSError):
                safe_files.write_regular_file(link, b"changed")
            self.assertEqual(outside.read_text(encoding="utf-8"), "sentinel")

    def test_refuses_symlink_substituted_between_inspection_and_open(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "manifest.jsonl"
            outside = root / "outside.jsonl"
            target.write_text('{"safe": true}', encoding="utf-8")
            outside.write_text("sentinel", encoding="utf-8")
            real_open = safe_files.os.open
            swapped = {"done": False}

            def racing_open(path, *args, **kwargs):
                if path == target.name and kwargs.get("dir_fd") is not None and not swapped["done"]:
                    swapped["done"] = True
                    target.unlink()
                    target.symlink_to(outside)
                return real_open(path, *args, **kwargs)

            with patch.object(safe_files.os, "open", side_effect=racing_open):
                with self.assertRaises(OSError):
                    safe_files.read_regular_file(target, 1024)
            self.assertTrue(swapped["done"])
            self.assertEqual(outside.read_text(encoding="utf-8"), "sentinel")

    def test_refuses_predictable_temporary_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sentinel = root / "sentinel"
            sentinel.write_text("untouched", encoding="utf-8")
            link = root / ".tokenizer.json.apollo-fixed.tmp"
            try:
                link.symlink_to(sentinel)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            with patch.object(safe_files.secrets, "token_hex", return_value="fixed"):
                with self.assertRaises(OSError):
                    safe_files.write_regular_file(root / "tokenizer.json", b"new")
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "untouched")

    def test_refuses_to_replace_a_destination_changed_during_serialization(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "checkpoint.pt"

            def writer(handle):
                handle.write(b"new checkpoint")
                target.write_text("concurrent writer", encoding="utf-8")

            with self.assertRaises(OSError):
                safe_files.atomic_write_file(target, writer)
            self.assertEqual(target.read_text(encoding="utf-8"), "concurrent writer")

    def test_failed_manifest_rewrite_keeps_previous_complete_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifest.jsonl"
            original = b'{"source_id":"previous"}\n'
            manifest.write_bytes(original)

            def fail_after_partial_write(handle):
                handle.write(b'{"source_id":"partial')
                raise OSError("synthetic disk interruption")

            with self.assertRaisesRegex(OSError, "synthetic disk interruption"):
                safe_files.atomic_write_file(manifest, fail_after_partial_write, maximum_bytes=4096)
            self.assertEqual(manifest.read_bytes(), original)
            self.assertFalse(list(root.glob(".manifest.jsonl.apollo-*.tmp")))

    def test_promotion_lock_refuses_symlink_lock_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            outside = root / "outside-lock"
            outside.write_text("sentinel", encoding="utf-8")
            lock = root / ".promotion.lock"
            try:
                lock.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            with self.assertRaises(OSError):
                with safe_files.exclusive_file_lock(lock):
                    self.fail("symlinked lock must never be acquired")
            self.assertEqual(outside.read_text(encoding="utf-8"), "sentinel")

    def test_cooperative_promotion_lock_serializes_two_writers(self):
        import threading
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lock_path = root / ".promotion.lock"
            order = []
            first_entered = threading.Event()
            release_first = threading.Event()

            def first():
                with safe_files.exclusive_file_lock(lock_path):
                    order.append("first-enter")
                    first_entered.set()
                    release_first.wait(timeout=5)
                    order.append("first-exit")

            def second():
                first_entered.wait(timeout=5)
                with safe_files.exclusive_file_lock(lock_path):
                    order.append("second-enter")

            one = threading.Thread(target=first)
            two = threading.Thread(target=second)
            one.start()
            two.start()
            self.assertTrue(first_entered.wait(timeout=5))
            release_first.set()
            one.join(timeout=5)
            two.join(timeout=5)
            self.assertFalse(one.is_alive())
            self.assertFalse(two.is_alive())
            self.assertEqual(order, ["first-enter", "first-exit", "second-enter"])

    def test_publishes_regular_file_with_private_permissions(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "tokenizer.json"
            safe_files.write_regular_file(target, b'{"format":"test"}')
            self.assertEqual(safe_files.read_regular_file(target, 1024), b'{"format":"test"}')
            self.assertEqual(target.stat().st_mode & 0o777, 0o600)


    def test_safe_unlink_removes_only_regular_entry_and_refuses_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "pending.txt"
            target.write_text("pending", encoding="utf-8")
            safe_files.unlink_regular_file(target)
            self.assertFalse(target.exists())

            outside = root / "outside.txt"
            outside.write_text("sentinel", encoding="utf-8")
            link = root / "linked.txt"
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            with self.assertRaises(OSError):
                safe_files.unlink_regular_file(link)
            self.assertTrue(link.is_symlink())
            self.assertEqual(outside.read_text(encoding="utf-8"), "sentinel")



if __name__ == "__main__":
    unittest.main()
