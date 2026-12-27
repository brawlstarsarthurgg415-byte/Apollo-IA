"""Explicit, single-job background trainer launcher.

This module deliberately uses only the Python standard library plus safe filesystem
primitives. PyTorch is loaded only by the child training process, never by the CLI.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from apollo.safe_files import SAFE_FILE_API, _open_directory_chain, exclusive_file_lock, read_regular_file, write_regular_file


def _private_directory(path: Path) -> None:
    path = Path(path).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    if not SAFE_FILE_API:
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise PermissionError(f"Training state path is not an owned real directory: {path}")
        # The CLI may still start, but worker operations fail closed in safe_files.
        return
    descriptor = _open_directory_chain(path)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISDIR(info.st_mode):
            raise OSError(f"Training state path is not a directory: {path}")
        if info.st_uid != os.getuid():
            raise PermissionError(f"Training state directory is not owned by the current user: {path}")
        os.fchmod(descriptor, 0o700)
    finally:
        os.close(descriptor)


class TrainingBackgroundWorker:
    """Launch and supervise one local train.py process without blocking the chat loop."""

    VERSION = 1
    ACTIVE = {"running", "paused", "stopping", "unknown"}

    def __init__(self, home: Path | None = None, training_dir: Path | None = None):
        self.home = Path(home).expanduser() if home else Path.home() / ".apollo"
        self.training_dir = Path(training_dir).resolve() if training_dir else Path(__file__).resolve().parents[1]
        self.script = self.training_dir / "train.py"
        self.jobs_dir = self.home / "training_jobs"
        self.state_path = self.home / "training-worker.json"
        self.lock_path = self.home / ".training-worker.lock"
        self._processes: dict[str, subprocess.Popen] = {}
        _private_directory(self.home)
        _private_directory(self.jobs_dir)

    def _load(self) -> dict[str, Any]:
        try:
            raw = read_regular_file(self.state_path, 4 * 1024 * 1024)
        except FileNotFoundError:
            return {"version": self.VERSION, "jobs": []}
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Training worker state is corrupt; refusing to overwrite it.") from exc
        if (not isinstance(value, dict) or value.get("version") != self.VERSION
                or not isinstance(value.get("jobs"), list)
                or not all(isinstance(job, dict) for job in value["jobs"])):
            raise ValueError("Training worker state has an invalid format; refusing to overwrite it.")
        return value

    def _save(self, value: dict[str, Any]) -> None:
        write_regular_file(
            self.state_path,
            json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8"),
            maximum_bytes=4 * 1024 * 1024,
        )

    @staticmethod
    def _event(job: dict[str, Any], status: str, message: str) -> None:
        job["status"] = status
        job["message"] = message
        job["updated_at"] = time.time()
        events = job.setdefault("events", [])
        events.append({"at": job["updated_at"], "status": status, "message": message[:500]})
        if len(events) > 200:
            del events[:-200]

    def _pid_state(self, job: dict[str, Any]) -> bool | None:
        """True=verified alive, False=dead/different PID, None=not safely inspectable."""
        try:
            pid = int(job["pid"])
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except (PermissionError, OSError, KeyError, TypeError, ValueError):
            return None
        proc_cmdline = Path(f"/proc/{pid}/cmdline")
        try:
            command = proc_cmdline.read_bytes()
        except OSError:
            return None
        expected = os.fsencode(str(self.script))
        if expected not in command:
            return False
        try:
            return os.getpgid(pid) == pid
        except OSError:
            return None

    def _refresh_locked(self, state: dict[str, Any]) -> None:
        changed = False
        for job in state["jobs"]:
            if job.get("status") not in self.ACTIVE:
                continue
            process = self._processes.get(str(job.get("id")))
            if process is not None:
                return_code = process.poll()
                if return_code is not None:
                    job["exit_code"] = int(return_code)
                    if job.get("status") == "stopping":
                        self._event(job, "stopped", "Processo encerrado; retome pelo último checkpoint completo.")
                    elif return_code == 0:
                        self._event(job, "completed", "Treino finalizado; resumo/checkpoint gravados pelo train.py.")
                    else:
                        self._event(job, "failed", f"Processo terminou com código {return_code}; confira o log e o último checkpoint.")
                    changed = True
                continue
            alive = self._pid_state(job)
            if alive is False:
                summary = Path(job.get("out", "")) / "training-summary.json"
                completed = False
                try:
                    summary_raw = read_regular_file(summary, 256_000)
                    summary_stat = os.stat(summary, follow_symlinks=False)
                    signature = [hashlib.sha256(summary_raw).hexdigest(), int(summary_stat.st_mtime_ns), int(summary_stat.st_ino)]
                    result = json.loads(summary_raw.decode("utf-8"))
                    completed = (
                        isinstance(result, dict)
                        and result.get("status") == "experimental_training_completed"
                        and signature != job.get("summary_signature_before")
                    )
                except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                    pass
                if completed:
                    self._event(job, "completed", "Resumo de treino concluído encontrado após reiniciar a CLI.")
                elif job.get("status") == "stopping":
                    self._event(job, "stopped", "Processo interrompido; use /train resume para retomar do último checkpoint.")
                else:
                    self._event(job, "interrupted", "Processo não está ativo; o último checkpoint permanece disponível para retomada.")
                changed = True
            elif alive is None and job.get("status") != "unknown":
                self._event(job, "unknown", "Não foi possível verificar o PID com segurança; nenhuma nova tarefa será iniciada.")
                changed = True
        if changed:
            self._save(state)

    def _normalise(self, options: dict[str, Any], *, resume: bool = False) -> dict[str, Any]:
        if not self.script.is_file():
            raise FileNotFoundError(f"Training entry point not found: {self.script}")
        defaults = {
            "data": self.training_dir / "data" / "corpus",
            "validation_data": self.training_dir / "data" / "validation",
            "steps": 100, "batch_size": 4, "context": 128, "width": 64,
            "layers": 2, "heads": 2, "vocab_size": 512, "lr": 3e-4,
            "checkpoint_every": 10, "checkpoint_reserve_mb": 64, "log_every": 10,
            "seed": 42, "gpu_mode": "auto", "gpu_index": 0,
            "resume_lr_policy": "checkpoint", "resume_data_policy": "strict",
            "cpu_threads": 1, "out": None,
        }
        values = {**defaults, **options}
        if not values.get("out"):
            raise ValueError("Choose a versioned output directory with --out.")
        for field in ("steps", "batch_size", "context", "width", "layers", "heads", "vocab_size",
                      "checkpoint_every", "checkpoint_reserve_mb", "log_every", "cpu_threads"):
            try:
                values[field] = int(values[field])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{field} must be a positive integer.") from exc
            if values[field] < 1:
                raise ValueError(f"{field} must be a positive integer.")
        if values["cpu_threads"] > max(1, os.cpu_count() or 1):
            raise ValueError("cpu_threads cannot exceed the available logical CPU count.")
        if values["width"] % values["heads"]:
            raise ValueError("width must be divisible by heads.")
        try:
            values["lr"] = float(values["lr"])
        except (TypeError, ValueError) as exc:
            raise ValueError("lr must be a finite positive number.") from exc
        if not math.isfinite(values["lr"]) or values["lr"] <= 0:
            raise ValueError("lr must be a finite positive number.")
        if values["gpu_mode"] not in {"auto", "one", "two"}:
            raise ValueError("gpu_mode must be auto, one or two.")
        if values["resume_lr_policy"] not in {"checkpoint", "requested"}:
            raise ValueError("resume_lr_policy must be checkpoint or requested.")
        if values["resume_data_policy"] not in {"strict", "update"}:
            raise ValueError("resume_data_policy must be strict or update.")
        resolved = {}
        for key in ("data", "validation_data", "out"):
            path = Path(values[key]).expanduser()
            if not path.is_absolute():
                path = self.training_dir / path
            resolved[key] = path.resolve(strict=False)
        if resolved["data"] == resolved["validation_data"]:
            raise ValueError("Training and validation directories must be different.")
        for dataset_key in ("data", "validation_data"):
            dataset = resolved[dataset_key]
            if resolved["out"] == dataset or dataset in resolved["out"].parents:
                raise ValueError("The output directory cannot be inside a dataset directory.")
        values.update({key: str(path) for key, path in resolved.items()})
        values["resume"] = bool(resume)
        values["cpu_only"] = bool(values.get("cpu_only", False))
        return values

    def _argv(self, options: dict[str, Any]) -> list[str]:
        argv = [
            sys.executable, str(self.script),
            "--data", options["data"],
            "--validation-data", options["validation_data"],
            "--out", options["out"],
            "--steps", str(options["steps"]),
            "--batch-size", str(options["batch_size"]),
            "--context", str(options["context"]),
            "--width", str(options["width"]),
            "--layers", str(options["layers"]),
            "--heads", str(options["heads"]),
            "--vocab-size", str(options["vocab_size"]),
            "--lr", str(options["lr"]),
            "--resume-lr-policy", options["resume_lr_policy"],
            "--resume-data-policy", options["resume_data_policy"],
            "--checkpoint-every", str(options["checkpoint_every"]),
            "--checkpoint-reserve-mb", str(options["checkpoint_reserve_mb"]),
            "--log-every", str(options["log_every"]),
            "--seed", str(options["seed"]),
            "--gpu-mode", options["gpu_mode"],
            "--gpu-index", str(options["gpu_index"]),
        ]
        if options["resume"]:
            argv.append("--resume")
        return argv

    @staticmethod
    def _open_log(path: Path):
        if not hasattr(os, "O_NOFOLLOW"):
            raise OSError("Background training requires O_NOFOLLOW for safe log creation.")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(path, flags, 0o600)
        return os.fdopen(fd, "ab")

    def _start_locked(self, state: dict[str, Any], options: dict[str, Any], parent_job_id: str | None = None) -> dict[str, Any]:
        self._refresh_locked(state)
        active = [job for job in state["jobs"] if job.get("status") in self.ACTIVE]
        if active:
            raise RuntimeError(
                f"Já existe um treino ativo ({active[0].get('id')}, estado {active[0].get('status')})."
            )
        if options["resume"]:
            if not hasattr(os, "O_NOFOLLOW"):
                raise OSError("Resume requires O_NOFOLLOW to inspect checkpoint inputs safely.")
            for path in (Path(options["out"]) / "checkpoint.pt", Path(options["out"]) / "tokenizer.json"):
                # Reject obvious special files before open, then keep O_NONBLOCK so
                # a concurrent FIFO substitution cannot hang the CLI while holding
                # the worker lock. The opened descriptor is identity-checked too.
                before = os.stat(path, follow_symlinks=False)
                if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                    raise ValueError(f"Resume input is not a unique regular file: {path.name}")
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
                fd = os.open(path, flags)
                try:
                    info = os.fstat(fd)
                    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                            or (info.st_dev, info.st_ino) != (before.st_dev, before.st_ino)):
                        raise ValueError(f"Resume input changed or is not a unique regular file: {path.name}")
                finally:
                    os.close(fd)
        elif (Path(options["out"]) / "checkpoint.pt").exists():
            raise FileExistsError("Checkpoint already exists in --out; use /train resume ID or choose a new version directory.")

        job_id = secrets.token_hex(6)
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
        _private_directory(job_dir)
        log_path = job_dir / "train.log"
        argv = self._argv(options)
        env = os.environ.copy()
        thread_count = str(options["cpu_threads"])
        env["OMP_NUM_THREADS"] = thread_count
        env["MKL_NUM_THREADS"] = thread_count
        env["OPENBLAS_NUM_THREADS"] = thread_count
        env["PYTHONUNBUFFERED"] = "1"
        if options["cpu_only"]:
            env["CUDA_VISIBLE_DEVICES"] = ""
        process = None
        summary_path = Path(options["out"]) / "training-summary.json"
        summary_signature_before = None
        try:
            old_summary = read_regular_file(summary_path, 256_000)
            old_stat = os.stat(summary_path, follow_symlinks=False)
            summary_signature_before = [hashlib.sha256(old_summary).hexdigest(), int(old_stat.st_mtime_ns), int(old_stat.st_ino)]
        except FileNotFoundError:
            pass
        with self._open_log(log_path) as log_handle:
            process = subprocess.Popen(
                argv, cwd=str(self.training_dir), env=env,
                stdin=subprocess.DEVNULL, stdout=log_handle, stderr=subprocess.STDOUT,
                close_fds=True, start_new_session=True,
            )
        try:
            job = {
                "id": job_id, "parent_job_id": parent_job_id,
                "status": "running", "message": "Treino iniciado em processo separado; a CLI permanece disponível.",
                "created_at": time.time(), "updated_at": time.time(),
                "pid": process.pid, "out": options["out"], "log": str(log_path),
                "checkpoint": str(Path(options["out"]) / "checkpoint.pt"),
                "options": options, "command": argv,
                "summary_signature_before": summary_signature_before,
                "events": [{"at": time.time(), "status": "running", "message": "Processo de treino iniciado."}],
            }
            state["jobs"].insert(0, job)
            state["jobs"] = state["jobs"][:100]
            self._save(state)
            self._processes[job_id] = process
            return dict(job)
        except Exception:
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except OSError:
                    pass
            raise

    def start(self, options: dict[str, Any]) -> dict[str, Any]:
        if os.name != "posix" or not hasattr(os, "killpg"):
            raise OSError("Background training requires POSIX process-group support.")
        normalized = self._normalise(options)
        with exclusive_file_lock(self.lock_path):
            state = self._load()
            return self._start_locked(state, normalized)

    def list_jobs(self) -> list[dict[str, Any]]:
        with exclusive_file_lock(self.lock_path):
            state = self._load()
            self._refresh_locked(state)
            return [dict(job) for job in state["jobs"]]

    def _find(self, state: dict[str, Any], job_id: str) -> dict[str, Any]:
        for job in state["jobs"]:
            if job.get("id") == job_id:
                return job
        raise KeyError(f"Training job not found: {job_id}")

    def _signal(self, job_id: str, sig: int, expected: set[str], new_status: str, message: str) -> dict[str, Any]:
        with exclusive_file_lock(self.lock_path):
            state = self._load()
            self._refresh_locked(state)
            job = self._find(state, job_id)
            if job.get("status") not in expected:
                raise ValueError(f"Cannot change job in state {job.get('status')}.")
            if self._pid_state(job) is not True:
                self._event(job, "unknown", "PID não pôde ser confirmado; sinal não enviado.")
                self._save(state)
                raise RuntimeError("Não foi possível confirmar o processo de treino; nenhum sinal foi enviado.")
            os.killpg(int(job["pid"]), sig)
            self._event(job, new_status, message)
            self._save(state)
            return dict(job)

    def pause(self, job_id: str) -> dict[str, Any]:
        return self._signal(job_id, signal.SIGSTOP, {"running"}, "paused",
                            "Pausado; o checkpoint mais recente permanece intacto.")

    def continue_job(self, job_id: str) -> dict[str, Any]:
        return self._signal(job_id, signal.SIGCONT, {"paused"}, "running",
                            "Processo continuado a partir do estado em memória.")

    def stop(self, job_id: str) -> dict[str, Any]:
        return self._signal(job_id, signal.SIGTERM, {"running", "paused"}, "stopping",
                            "Parada solicitada; a retomada usará o último checkpoint completo.")

    def resume(self, job_id: str, additional_steps: int | None = None) -> dict[str, Any]:
        with exclusive_file_lock(self.lock_path):
            state = self._load()
            self._refresh_locked(state)
            previous = self._find(state, job_id)
            if previous.get("status") in self.ACTIVE:
                raise ValueError("Treino ainda ativo; use /train continue se estiver pausado.")
            options = dict(previous.get("options") or {})
            if additional_steps is not None:
                options["steps"] = int(additional_steps)
            options["resume"] = True
            normalized = self._normalise(options, resume=True)
            return self._start_locked(state, normalized, parent_job_id=job_id)
