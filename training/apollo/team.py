"""Persistent agent/role catalog and approved work queue; no LLM execution."""
import json, os, re, tempfile, time, uuid
from pathlib import Path
from typing import Any

DEFAULT_ROLES = {
    "chief": "Agente chefe fixo: recebe pedidos, apresenta planos e consolida resultados.",
    "programming": "Programação, depuração e integração de software.",
    "research": "Pesquisa pública, fontes e proveniência.",
    "ideas": "Ideação, alternativas e arquitetura conceitual.",
    "game_design": "Design de jogos, mecânicas, níveis e balanceamento.",
    "testing": "Testes, reprodução de erros e validação.",
    "review": "Revisão de código, qualidade e riscos.",
    "ai_creation": "Arquitetura, dados, treinamento e avaliação de IA própria.",
    "modeling_3d": "Modelagem 3D, topologia, UV, rig e assets.",
    "image_creation": "Criação e avaliação de imagens.",
    "painting": "Pintura digital, materiais e texturas.",
    "video_creation": "Planejamento e criação de vídeo.",
    "video_editing": "Montagem, edição e pós-produção de vídeo.",
}
MAX_REGISTERED_AGENTS = 200
MAX_ACTIVE_AGENTS = 100
MAX_ROLES = 250

def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".apollo-team-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        Path(temporary).replace(path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()

def suggest_roles(description: str) -> list[str]:
    """Transparent keyword router for draft plans; not an AI chief."""
    text = description.casefold()
    roles = ["ideas", "research", "programming", "testing", "review"]
    if any(word in text for word in ("jogo", "game", "fase", "personagem")):
        roles = ["ideas", "game_design", "programming", "modeling_3d", "image_creation", "testing", "review"]
    if any(word in text for word in ("3d", "robô", "robo", "modelo 3d", "malha")):
        roles = ["ideas", "modeling_3d", "image_creation", "programming", "testing", "review"]
    padded = " " + text + " "
    if any((" " + term + " ") in padded for term in ("ia", "inteligência artificial", "modelo de linguagem", "treinar modelo", "treinar um modelo")):
        roles = ["ideas", "research", "ai_creation", "programming", "testing", "review"]
    if any(word in text for word in ("vídeo", "video", "edição", "editar vídeo")):
        roles = ["ideas", "video_creation", "video_editing", "image_creation", "review"]
    if any(word in text for word in ("imagem", "pintura", "textura", "ilustração")):
        roles = ["ideas", "image_creation", "painting", "review"]
    return list(dict.fromkeys(roles))

class AgentCatalog:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.path = self.directory / "team.json"
        self.state = {"version": 1, "roles": dict(DEFAULT_ROLES), "agents": [], "plans": [], "tasks": [], "concurrency_limit": 1}
        self.load()
    def load(self) -> None:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            if value.get("version") == 1:
                self.state.update(value)
        except (OSError, ValueError, TypeError):
            pass
        for key, default in (("roles", dict(DEFAULT_ROLES)), ("agents", []), ("plans", []), ("tasks", []), ("concurrency_limit", 1)):
            self.state.setdefault(key, default)
    def save(self) -> None:
        _atomic_json(self.path, self.state)
    def register_role(self, role_id: str, description: str) -> None:
        role_id = re.sub(r"[^a-z0-9_-]", "", role_id.casefold())[:40]
        if not role_id or not description.strip() or len(description) > 300:
            raise ValueError("Papel inválido ou descrição maior que 300 caracteres.")
        if role_id in self.state["roles"]:
            raise ValueError("Esse papel já existe.")
        if len(self.state["roles"]) >= MAX_ROLES:
            raise ValueError("Limite de 250 papéis atingido.")
        self.state["roles"][role_id] = description.strip()
        self.save()
    def register_agent(self, role: str, name: str = "", instructions: str = "") -> dict[str, Any]:
        if role not in self.state["roles"]:
            raise ValueError("Papel desconhecido. Use /roles e cadastre-o antes.")
        if len(self.state["agents"]) >= MAX_REGISTERED_AGENTS:
            raise ValueError("Limite de 200 agentes cadastrados/aguardando atingido.")
        if len(name) > 60 or len(instructions) > 2000:
            raise ValueError("Nome ou instruções excedem o limite.")
        agent = {
            "id": uuid.uuid4().hex[:12], "name": name.strip() or f"{role}-{len(self.state['agents']) + 1}",
            "role": role, "instructions": instructions.strip(), "requested_tools": [], "enabled_tools": [],
            "status": "registered_waiting_for_model", "created_at": time.time(),
        }
        self.state["agents"].append(agent)
        self.save()
        return agent
    def set_concurrency(self, limit: int) -> int:
        value = int(limit)
        if not 1 <= value <= MAX_ACTIVE_AGENTS:
            raise ValueError("Concorrência configurável deve ficar entre 1 e 100.")
        self.state["concurrency_limit"] = value
        self.save()
        return value
    def draft_plan(self, description: str, roles: list[str] | None = None, code_graph_context: str = "") -> dict[str, Any]:
        clean = " ".join(description.split())[:1000]
        if not clean:
            raise ValueError("Descreva a tarefa.")
        chosen = list(dict.fromkeys(roles or suggest_roles(clean)))
        if not chosen or any(role not in self.state["roles"] for role in chosen):
            raise ValueError("O plano contém um papel inexistente.")
        graph_context = str(code_graph_context or "").replace("\\r\\n", "\\n").strip()[:2400]
        plan = {"id": uuid.uuid4().hex[:10], "description": clean, "roles": chosen,
                "status": "pending_user_approval", "routing": "keyword_rules_v1_not_ai",
                "code_graph_context": graph_context,
                "created_at": time.time(), "tasks": []}
        for index, role in enumerate(chosen):
            dependencies = []
            if role == "testing" and "programming" in chosen:
                dependencies.append(chosen.index("programming"))
            if role == "review" and "programming" in chosen:
                dependencies.append(chosen.index("programming"))
            plan["tasks"].append({"index": index, "role": role, "depends_on_indices": dependencies})
        self.state["plans"].append(plan)
        self.save()
        return plan
    def approve_plan(self, plan_id: str) -> list[dict[str, Any]]:
        plan = next((item for item in self.state["plans"] if item["id"] == plan_id), None)
        if plan is None:
            raise KeyError("Plano não encontrado.")
        if plan["status"] != "pending_user_approval":
            raise ValueError("Plano já foi aprovado ou recusado.")
        created, task_ids = [], []
        for entry in plan["tasks"]:
            task_id, role = uuid.uuid4().hex[:12], entry["role"]
            matching = next((agent for agent in self.state["agents"] if agent["role"] == role), None)
            dependencies = [task_ids[index] for index in entry["depends_on_indices"]]
            task = {
                "id": task_id, "plan_id": plan_id, "description": plan["description"],
                "role": role, "agent_id": matching["id"] if matching else None,
                "depends_on": dependencies, "workspace": f"workspaces/{task_id}",
                "status": "queued", "progress": "Na fila; aguardando modelo próprio e executor seguro.",
                "executor_state": "blocked_no_model_or_safe_executor", "result": None,
                "code_graph_context": plan.get("code_graph_context", ""),
                "events": [{"at": time.time(), "status": "queued", "message": "Aprovado para fila; ainda sem execução."}],
            }
            created.append(task)
            task_ids.append(task_id)
        self.state["tasks"].extend(created)
        plan["status"] = "approved_queued_not_executing"
        plan["approved_at"] = time.time()
        self.save()
        return created
    def reject_plan(self, plan_id: str) -> None:
        plan = next((item for item in self.state["plans"] if item["id"] == plan_id), None)
        if plan is None:
            raise KeyError("Plano não encontrado.")
        if plan["status"] != "pending_user_approval":
            raise ValueError("Plano já foi aprovado ou recusado.")
        plan["status"] = "rejected"
        plan["rejected_at"] = time.time()
        self.save()
    def snapshot(self) -> dict[str, Any]:
        return {
            "roles": len(self.state["roles"]), "registered_agents": len(self.state["agents"]),
            "max_registered_agents": MAX_REGISTERED_AGENTS, "concurrency_limit": self.state["concurrency_limit"],
            "max_active_agents": MAX_ACTIVE_AGENTS, "active_agents": 0, "functional_ai_agents": 0,
            "pending_plans": sum(plan["status"] == "pending_user_approval" for plan in self.state["plans"]),
            "queued_tasks": sum(task["status"] == "queued" for task in self.state["tasks"]),
        }
