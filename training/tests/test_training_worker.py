import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import threading
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

from apollo.training_worker import TrainingBackgroundWorker


class TrainingBackgroundWorkerTests(unittest.TestCase):
    def _worker(self, root):
        training = root / "training"
        training.mkdir()
        (training / "train.py").write_text(
            "import os, time\nfrom pathlib import Path\n"
            "Path(os.environ['APOLLO_TEST_MARKER']).write_text('spawned', encoding='utf-8')\n"
            "time.sleep(5)\n",
            encoding="utf-8",
        )
        return TrainingBackgroundWorker(home=root / "home", training_dir=training), training

    def _options(self, out="runs/version-001"):
        return {
            "out": out, "steps": 3, "checkpoint_every": 1,
            "cpu_threads": 1, "cpu_only": True,
        }

    def test_resume_rejects_fifo_without_blocking_and_releases_worker_lock(self):
        if not hasattr(os, "mkfifo"):
            self.skipTest("FIFO creation is not supported")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            worker, _training = self._worker(root)
            out = root / "runs" / "fifo-resume"
            out.mkdir(parents=True)
            os.mkfifo(out / "checkpoint.pt")
            (out / "tokenizer.json").write_text("{}", encoding="utf-8")
            options = worker._normalise(self._options(str(out)))
            worker._save({
                "version": 1,
                "jobs": [{
                    "id": "fifo-job", "status": "interrupted", "options": options,
                    "out": str(out), "events": [],
                }],
            })
            result = {}

            def attempt_resume():
                try:
                    worker.resume("fifo-job", additional_steps=1)
                except Exception as exc:
                    result["error"] = exc

            thread = threading.Thread(target=attempt_resume, daemon=True)
            thread.start()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive(), "resume blocked while inspecting checkpoint.pt FIFO")
            self.assertIsInstance(result.get("error"), ValueError)
            self.assertRegex(str(result["error"]), "regular file")
            # Acquiring the same lock again proves the exception path released flock.
            jobs = worker.list_jobs()
            self.assertEqual(jobs[0]["status"], "interrupted")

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
            (training / "train.py").write_text("pass", encoding="utf-8")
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

    def test_cli_microtraining_starts_and_resumes_a_real_synthetic_cpu_run(self):
        from apollo.cli import ApolloShell

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_dir = root / "datasets" / "corpus"
            validation_dir = root / "datasets" / "validation"
            train_dir.mkdir(parents=True)
            validation_dir.mkdir(parents=True)
            train_docs = [
                ("sum.py.txt", "def soma(a, b):\n    return a + b\n" * 20),
                ("double.py.txt", "def dobro(value):\n    return value * 2\n" * 20),
            ]
            validation_docs = [("subtract.py.txt", "def subtrai(a, b):\n    return a - b\n" * 20)]

            def write_split(folder, documents, split, project):
                rows = []
                for name, content in documents:
                    raw = content.encode("utf-8")
                    (folder / name).write_bytes(raw)
                    rows.append({
                        "source_id": project + ":" + name, "project": project,
                        "url": "https://raw.githubusercontent.com/apollo-fixtures/synthetic-training/main/fixture.py",
                        "revision": "cli-microtrain-synthetic-v1", "license": "MIT",
                        "attribution": "Apollo synthetic CLI microtraining fixture",
                        "sha256": hashlib.sha256(raw).hexdigest(), "file": name,
                        "split": split, "human_reviewed": True, "license_verified": True,
                        "terms_reviewed": True, "robots_reviewed": True,
                        "privacy_reviewed": True, "approved": True,
                    })
                (folder / "manifest.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
                )

            write_split(train_dir, train_docs, "corpus", "apollo-synthetic-training-project")
            write_split(validation_dir, validation_docs, "validation", "apollo-synthetic-validation-project")
            out = root / "runs" / "cli-microtrain-v001"
            with patch.dict(os.environ, {"APOLLO_HOME": str(root / "apollo-home")}):
                shell = ApolloShell(color=False)
                start_command = (
                    f"/train start --data {train_dir} --validation-data {validation_dir} --out {out} "
                    "--steps 1 --batch-size 2 --context 8 --width 16 --layers 1 --heads 2 "
                    "--vocab-size 270 --lr 0.001 --checkpoint-every 1 --checkpoint-reserve-mb 1 "
                    "--log-every 1 --seed 23 --gpu-mode auto --gpu-index 0 --cpu-threads 1 --cpu-only"
                )
                output = StringIO()
                with redirect_stdout(output):
                    self.assertTrue(shell.command(start_command))
                first = shell.training_worker.list_jobs()[0]
                first_status = self._wait_for_terminal_job(shell.training_worker, first["id"])
                self.assertEqual(
                    first_status["status"], "completed",
                    Path(first["log"]).read_text(encoding="utf-8", errors="replace"),
                )
                self.assertTrue((out / "checkpoint.pt").is_file())

                job_id = first["id"]
                resume_output = StringIO()
                with redirect_stdout(resume_output):
                    self.assertTrue(shell.command("/train resume " + job_id + " --steps 1"))
                second = shell.training_worker.list_jobs()[0]
                self.assertNotEqual(second["id"], job_id)
                second_status = self._wait_for_terminal_job(shell.training_worker, second["id"])
                self.assertEqual(
                    second_status["status"], "completed",
                    Path(second["log"]).read_text(encoding="utf-8", errors="replace"),
                )
                summary = json.loads((out / "training-summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["steps"], 2)
                self.assertTrue(summary["optimizer_resumed"])
                self.assertFalse(summary["pretrained_weights"])

    @staticmethod
    def _wait_for_terminal_job(worker, job_id, timeout=90):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            jobs = worker.list_jobs()
            job = next(item for item in jobs if item["id"] == job_id)
            if job["status"] in {"completed", "failed", "stopped", "interrupted", "unknown"}:
                return job
            time.sleep(0.05)
        raise AssertionError(f"Training job {job_id} did not finish within {timeout}s.")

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
