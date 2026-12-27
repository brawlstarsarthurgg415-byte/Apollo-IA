import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from apollo.training_worker import TrainingBackgroundWorker


class TrainingBackgroundWorkerTests(unittest.TestCase):
    def _worker(self, root):
        training = root / "training"
        training.mkdir()
        (training / "train.py").write_text(
            "import os, time\nfrom pathlib import Path\n"
            "Path(os.environ['APOLLO_TEST_MARKER']).write_text('spawned', encoding='utf-8')\n"
            "time.sleep(0.75)\n",
            encoding="utf-8",
        )
        return TrainingBackgroundWorker(home=root / "home", training_dir=training), training

    def _options(self, out="runs/version-001"):
        return {
            "out": out, "steps": 3, "checkpoint_every": 1,
            "cpu_threads": 1, "cpu_only": True,
        }

    def test_worker_refuses_symlinked_private_home_without_chmod_target(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            outside = root / "outside"
            outside.mkdir()
            outside.chmod(0o755)
            original_mode = outside.stat().st_mode & 0o777
            link = root / "apollo-home"
            try:
                link.symlink_to(outside, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            training = root / "training"
            training.mkdir()
            (training / "train.py").write_text("pass\\n", encoding="utf-8")
            with self.assertRaises(OSError):
                TrainingBackgroundWorker(home=link, training_dir=training)
            self.assertEqual(outside.stat().st_mode & 0o777, original_mode)
            self.assertFalse((outside / "training_jobs").exists())

    def test_importing_background_worker_does_not_import_torch(self):
        with tempfile.TemporaryDirectory() as temp:
            code = (
                "import sys; from apollo.training_worker import TrainingBackgroundWorker; "
                "assert 'torch' not in sys.modules"
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            result = subprocess.run(
                [sys.executable, "-c", code], cwd=temp, env=env,
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_start_spawns_a_detached_child_and_returns_before_it_finishes(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ, {"APOLLO_TEST_MARKER": str(Path(temp) / "started.txt")}
        ):
            root = Path(temp)
            worker, training = self._worker(root)
            job = worker.start(self._options())

            self.assertEqual(job["status"], "running")
            self.assertTrue(job["pid"] > 0)
            self.assertTrue(Path(job["log"]).is_file())
            self.assertEqual(job["command"][1], str(training / "train.py"))
            self.assertNotIn("shell", job)
            self.assertIs(worker._pid_state(job), True)
            marker = root / "started.txt"
            deadline = time.time() + 5
            while time.time() < deadline and not marker.exists():
                self.assertIs(worker._pid_state(job), True)
                time.sleep(0.02)
            self.assertTrue(
                marker.is_file(),
                Path(job["log"]).read_text(encoding="utf-8", errors="replace"),
            )
            stopped = worker.stop(job["id"])
            self.assertEqual(stopped["status"], "stopping")
            deadline = time.time() + 5
            status = "stopping"
            while time.time() < deadline:
                items = worker.list_jobs()
                status = items[0]["status"]
                if status != "stopping":
                    break
                time.sleep(0.02)
            self.assertEqual(status, "stopped")
            self.assertEqual(marker.read_text(encoding="utf-8"), "spawned")

    def test_start_uses_argument_list_cpu_limits_and_no_shell(self):
        class FakeProcess:
            pid = 54321
            poll = Mock(return_value=None)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            worker, _training = self._worker(root)
            with patch("apollo.training_worker.subprocess.Popen", return_value=FakeProcess()) as popen:
                job = worker.start(self._options())
            argv = popen.call_args.args[0]
            kwargs = popen.call_args.kwargs
            self.assertIsInstance(argv, list)
            self.assertNotIn("shell", kwargs)
            self.assertTrue(kwargs["start_new_session"])
            self.assertEqual(kwargs["env"]["OMP_NUM_THREADS"], "1")
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertIn("--checkpoint-every", argv)
            self.assertEqual(job["status"], "running")

    def test_only_one_training_process_can_be_active(self):
        class FakeProcess:
            pid = 54322
            poll = Mock(return_value=None)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            worker, _training = self._worker(root)
            with patch("apollo.training_worker.subprocess.Popen", return_value=FakeProcess()):
                worker.start(self._options("runs/one"))
                with self.assertRaisesRegex(RuntimeError, "Já existe um treino ativo"):
                    worker.start(self._options("runs/two"))

    def test_pause_continue_and_stop_signal_only_verified_process_group(self):
        class FakeProcess:
            pid = 54323
            poll = Mock(return_value=None)

        with tempfile.TemporaryDirectory() as temp:
            worker, _training = self._worker(Path(temp))
            with patch("apollo.training_worker.subprocess.Popen", return_value=FakeProcess()):
                job = worker.start(self._options())
            with patch.object(worker, "_pid_state", return_value=True), patch(
                "apollo.training_worker.os.killpg"
            ) as killpg:
                paused = worker.pause(job["id"])
                continued = worker.continue_job(job["id"])
                stopped = worker.stop(job["id"])
            self.assertEqual(paused["status"], "paused")
            self.assertEqual(continued["status"], "running")
            self.assertEqual(stopped["status"], "stopping")
            self.assertEqual(killpg.call_count, 3)

    def test_resume_requires_real_checkpoint_files_and_reuses_saved_options(self):
        class FakeProcess:
            def __init__(self, pid, code=None):
                self.pid = pid
                self.code = code

            def poll(self):
                return self.code

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            worker, _training = self._worker(root)
            first = FakeProcess(54324, None)
            with patch("apollo.training_worker.subprocess.Popen", return_value=first):
                job = worker.start(self._options())
            output = Path(job["out"])
            output.mkdir(parents=True, exist_ok=True)
            (output / "checkpoint.pt").write_bytes(b"synthetic checkpoint")
            (output / "tokenizer.json").write_text("{}", encoding="utf-8")
            first.code = 1

            second = FakeProcess(54325, None)
            with patch("apollo.training_worker.subprocess.Popen", return_value=second) as popen:
                resumed = worker.resume(job["id"], additional_steps=7)
            self.assertTrue(resumed["options"]["resume"])
            self.assertEqual(resumed["options"]["steps"], 7)
            self.assertEqual(resumed["parent_job_id"], job["id"])
            self.assertIn("--resume", popen.call_args.args[0])

    def test_stale_summary_is_not_mistaken_for_a_completed_restart(self):
        import hashlib
        import os

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            worker, _training = self._worker(root)
            out = root / "runs" / "version"
            out.mkdir(parents=True)
            summary = out / "training-summary.json"
            content = b'{"status":"experimental_training_completed"}'
            summary.write_bytes(content)
            info = summary.stat()
            signature = [hashlib.sha256(content).hexdigest(), int(info.st_mtime_ns), int(info.st_ino)]
            worker._save({
                "version": 1,
                "jobs": [{
                    "id": "stale-summary", "pid": 2_000_000_000, "status": "running",
                    "out": str(out), "summary_signature_before": signature, "events": [],
                }],
            })
            jobs = worker.list_jobs()
            self.assertEqual(jobs[0]["status"], "interrupted")
            self.assertIn("último checkpoint", jobs[0]["message"])

    def test_new_summary_after_restart_can_mark_a_process_completed(self):
        import hashlib

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            worker, _training = self._worker(root)
            out = root / "runs" / "version"
            out.mkdir(parents=True)
            summary = out / "training-summary.json"
            old = b'{"status":"old"}'
            summary.write_bytes(old)
            old_stat = summary.stat()
            before = [hashlib.sha256(old).hexdigest(), int(old_stat.st_mtime_ns), int(old_stat.st_ino)]
            new = b'{"status":"experimental_training_completed"}'
            summary.write_bytes(new)
            worker._save({
                "version": 1,
                "jobs": [{
                    "id": "new-summary", "pid": 2_000_000_000, "status": "running",
                    "out": str(out), "summary_signature_before": before, "events": [],
                }],
            })
            jobs = worker.list_jobs()
            self.assertEqual(jobs[0]["status"], "completed")

    def test_interrupted_process_is_marked_recoverable_after_cli_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            worker, _training = self._worker(root)
            state = {
                "version": 1,
                "jobs": [{
                    "id": "deadbeef", "pid": 2_000_000_000, "status": "running",
                    "out": str(root / "missing"), "events": [],
                }],
            }
            worker._save(state)
            jobs = worker.list_jobs()
            self.assertEqual(jobs[0]["status"], "interrupted")
            self.assertIn("último checkpoint", jobs[0]["message"])


if __name__ == "__main__":
    unittest.main()
