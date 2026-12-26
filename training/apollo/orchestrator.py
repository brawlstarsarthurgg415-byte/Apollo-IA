"""Bounded async task coordinator; callbacks are not automatically LLM agents."""
import asyncio
import hashlib
import json
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


@dataclass
class AgentTask:
    task_id: str
    role: str
    input: dict[str, Any]
    status: str = "queued"
    progress: str = "Aguardando"
    result: Any = None
    error: str | None = None
    events: list[dict[str, str]] = field(default_factory=list)


class ApprovalGate:
    """One-use in-process confirmation; explicitly not a security boundary."""
    PROTECTED = {
        "read_files", "write_files", "run_command", "network",
        "repository_write", "external_account", "destructive", "paid_resource",
    }

    def __init__(self, ttl_seconds: int = 120):
        self.ttl_seconds = max(1, min(int(ttl_seconds), 600))
        self._requests: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _fingerprint(details: Any) -> str:
        encoded = json.dumps(details, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def request(self, action: str, resource: str, details: Any) -> str:
        if action not in self.PROTECTED:
            raise ValueError("Ação não requer aprovação protegida.")
        approval_id = secrets.token_urlsafe(24)
        self._requests[approval_id] = {
            "action": action, "resource": str(resource),
            "fingerprint": self._fingerprint(details),
            "expires_at": time.monotonic() + self.ttl_seconds,
            "approved": False,
        }
        return approval_id

    def approve(self, approval_id: str) -> None:
        request = self._requests.get(approval_id)
        if request is None or time.monotonic() > request["expires_at"]:
            self._requests.pop(approval_id, None)
            raise PermissionError("Solicitação de aprovação ausente ou expirada.")
        request["approved"] = True

    def require(self, action: str, resource: str, details: Any, approval_id: str) -> None:
        if action not in self.PROTECTED:
            return
        request = self._requests.get(approval_id)
        if request is None:
            raise PermissionError(f"Aprovação explícita necessária para: {action}")
        if time.monotonic() > request["expires_at"]:
            self._requests.pop(approval_id, None)
            raise PermissionError("Aprovação expirada.")
        if not request["approved"]:
            raise PermissionError("Aprovação explícita pendente.")
        self._requests.pop(approval_id, None)
        valid = (
            request["action"] == action
            and request["resource"] == str(resource)
            and secrets.compare_digest(request["fingerprint"], self._fingerprint(details))
        )
        if not valid:
            raise PermissionError("Aprovação expirada ou não corresponde exatamente à ação/escopo.")


class AgentOrchestrator:
    def __init__(self, max_agents: int = 2, max_parallel: int = 100):
        if not 1 <= max_agents <= 100 or not 1 <= max_parallel <= 100:
            raise ValueError("Limites de agentes devem ficar entre 1 e 100")
        if max_agents > max_parallel:
            raise ValueError(
                f"Recursos insuficientes: foram solicitados {max_agents} slots, "
                f"mas o limite estimado/configurado é {max_parallel}."
            )
        self.max_agents = max_agents
        self.max_parallel = max_parallel
        self.tasks: dict[str, AgentTask] = {}
        self.last_summary: dict[str, Any] = {}

    async def run(self, tasks: list[AgentTask],
                  runner: Callable[[AgentTask, Callable[[str], None]], Awaitable[Any]]) -> list[AgentTask]:
        ids = [task.task_id for task in tasks]
        if len(set(ids)) != len(ids) or any(task_id in self.tasks for task_id in ids):
            raise ValueError("task_id duplicado")
        for task in tasks:
            self.tasks[task.task_id] = task
        semaphore = asyncio.Semaphore(self.max_agents)

        async def execute(task: AgentTask):
            async with semaphore:
                task.status = "running"
                task.progress = "Worker callback iniciado"
                task.events.append({"status": "running", "message": task.progress})

                def report(message: str):
                    task.progress = str(message)[:500]
                    task.events.append({"status": "running", "message": task.progress})

                try:
                    task.result = await runner(task, report)
                    task.status = "completed"
                    task.progress = "Resultado entregue ao orquestrador"
                    task.events.append({"status": "completed", "message": task.progress})
                except Exception as exc:
                    task.status = "failed"
                    task.error = type(exc).__name__
                    task.events.append({"status": "failed", "message": task.error})

        await asyncio.gather(*(execute(task) for task in tasks))
        self.last_summary = {
            "total": len(tasks),
            "completed": sum(task.status == "completed" for task in tasks),
            "failed": sum(task.status == "failed" for task in tasks),
            "results": [
                {"task_id": task.task_id, "role": task.role, "status": task.status, "result": task.result}
                for task in tasks
            ],
        }
        return tasks
