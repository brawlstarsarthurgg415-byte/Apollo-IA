"""Local setup and durable session state; background training uses a separate worker module."""
import json
import os
import platform
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any


def state_dir() -> Path:
    override = os.environ.get("APOLLO_HOME")
    return Path(override).expanduser() if override else Path.home() / ".apollo"


def _secure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        path.chmod(0o700)
    except OSError:
        pass


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    _secure_directory(path.parent)
    fd, temporary = tempfile.mkstemp(prefix=".apollo-", suffix=".tmp", dir=str(path.parent))
    try:
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            path.chmod(0o600)
        except OSError:
            pass
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_config() -> dict[str, Any]:
    path = state_dir() / "config.json"
    defaults = {
        "version": 1, "setup_completed": False, "runtime_mode": None, "gpu_mode": "auto", "gpu_index": 0,
        "requested_agents": 1, "max_worker_slots": 1, "memory_budget_mb": 1024,
        "max_runtime_seconds": 3600, "max_cost_usd": 0.0,
        "network_enabled": False, "persistent_enabled": False,
        "persistent_expires_at": None,
    }
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("version") == 1:
            defaults.update(raw)
    except (OSError, ValueError, TypeError):
        pass
    return defaults


def save_config(config: dict[str, Any]) -> None:
    _atomic_json(state_dir() / "config.json", config)


def is_termux() -> bool:
    prefix = os.environ.get("PREFIX", "")
    return bool(os.environ.get("TERMUX_VERSION")) or prefix.startswith("/data/data/com.termux")


def available_memory_mb() -> int | None:
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return max(1, int(pages * page_size / (1024 * 1024)))
    except (ValueError, OSError, AttributeError):
        return None


def inspect_environment() -> dict[str, Any]:
    termux = is_termux()
    return {
        "platform": platform.platform(), "python": platform.python_version(),
        "termux_detected": termux, "cpu_count": max(1, os.cpu_count() or 1),
        "available_memory_mb": available_memory_mb(),
        "docker_binary": shutil.which("docker") is not None,
        "podman_binary": shutil.which("podman") is not None,
        "bwrap_binary": shutil.which("bwrap") is not None,
        "isolation": "not_verified",
        "note": "A binary being installed does not prove that a usable, secure sandbox is available.",
    }


def estimate_worker_slots(config: dict[str, Any], env: dict[str, Any] | None = None) -> tuple[int, str]:
    env = env or inspect_environment()
    cpu_cap = max(1, min(int(env.get("cpu_count") or 1), int(config.get("cpu_budget", env.get("cpu_count") or 1))))
    memory = env.get("available_memory_mb")
    per_worker = max(256, int(config.get("memory_per_worker_mb", 1024)))
    memory_budget = max(256, int(config.get("memory_budget_mb", 1024)))
    usable_memory = min(int(memory), memory_budget) if memory else min(memory_budget, 1024)
    memory_cap = max(1, int(usable_memory // per_worker))
    budget_cap = max(1, min(100, int(config.get("max_worker_slots", 1))))
    effective = max(1, min(100, cpu_cap, memory_cap, budget_cap))
    return effective, f"estimativa conservadora: CPU={cpu_cap}, RAM={memory_cap}, teto configurado={budget_cap}; não é garantia de capacidade."


class PersistentJobStore:
    """Crash-recoverable task metadata only; it intentionally has no task executor."""
    def __init__(self, directory: Path | None = None):
        self.directory = directory or state_dir()
        self.path = self.directory / "jobs.json"
        self.state = {"version": 1, "jobs": []}
        self.load()

    def load(self) -> None:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            if value.get("version") == 1 and isinstance(value.get("jobs"), list):
                self.state = value
        except (OSError, ValueError, TypeError):
            self.state = {"version": 1, "jobs": []}
        changed = False
        for job in self.state["jobs"]:
            if job.get("status") == "running":
                job["status"] = "paused"
                job["message"] = "Processo interrompido; retomada exige verificação."
                job.setdefault("events", []).append({"at": time.time(), "status": "paused", "message": job["message"]})
                changed = True
        if changed:
            self.save()

    def save(self) -> None:
        _atomic_json(self.path, self.state)

    def create(self, description: str) -> dict[str, Any]:
        clean = " ".join(description.split())[:1000]
        if not clean:
            raise ValueError("Task description cannot be empty.")
        job = {
            "id": uuid.uuid4().hex[:10], "description": clean, "status": "blocked",
            "message": "Modelo de inferência próprio indisponível; nenhuma execução iniciada.",
            "created_at": time.time(), "updated_at": time.time(),
            "checkpoint": {"phase": "queued", "completed_units": 0},
            "events": [{"at": time.time(), "status": "blocked", "message": "Aguardando modelo próprio treinado e validado."}],
        }
        self.state["jobs"].insert(0, job)
        self.state["jobs"] = self.state["jobs"][:100]
        self.save()
        return job

    def _find(self, job_id: str | None) -> dict[str, Any]:
        for job in self.state["jobs"]:
            if job_id is None or job["id"] == job_id:
                return job
        raise KeyError("Tarefa não encontrada.")

    def pause(self, job_id: str | None = None) -> dict[str, Any]:
        job = self._find(job_id)
        if job["status"] in ("stopped", "completed", "expired"):
            raise ValueError(f"Não é possível pausar tarefa com estado {job['status']}.")
        return self._event(job, "paused", "Pausada pelo usuário; nenhum worker ativo.")

    def resume(self, job_id: str | None = None) -> dict[str, Any]:
        job = self._find(job_id)
        if job["status"] in ("stopped", "completed", "expired"):
            raise ValueError(f"Não é possível retomar tarefa com estado {job['status']}.")
        return self._event(job, "blocked", "Retomada registrada; execução bloqueada até haver modelo e executor seguro.")

    def stop(self, job_id: str | None = None) -> dict[str, Any]:
        job = self._find(job_id)
        return self._event(job, "stopped", "Parada solicitada pelo usuário.")

    def _event(self, job: dict[str, Any], status: str, message: str) -> dict[str, Any]:
        job["status"] = status
        job["message"] = message
        job["updated_at"] = time.time()
        job.setdefault("events", []).append({"at": time.time(), "status": status, "message": message})
        self.save()
        return job


def set_persistence(config: dict[str, Any], enabled: bool, duration_seconds: int | None = None) -> dict[str, Any]:
    config["persistent_enabled"] = bool(enabled)
    config["persistent_expires_at"] = (time.time() + duration_seconds) if enabled and duration_seconds else None
    save_config(config)
    return config


def persistence_state(config: dict[str, Any]) -> tuple[bool, str]:
    if not config.get("persistent_enabled"):
        return False, "desativado"
    expires = config.get("persistent_expires_at")
    if expires is not None and time.time() >= float(expires):
        config["persistent_enabled"] = False
        config["persistent_expires_at"] = None
        save_config(config)
        return False, "expirado"
    if expires is None:
        return True, "sem prazo configurado"
    return True, f"expira em aproximadamente {max(0, int((float(expires) - time.time()) / 3600))} h"
