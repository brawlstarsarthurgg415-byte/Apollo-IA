"""A local programming proposal agent; generated code is never executed."""
import json
import time
import uuid
from pathlib import Path

from apollo.runtime import state_dir
from apollo.inference import NoUsefulResponseError
from apollo.safe_files import write_regular_file


class ProgrammingAgent:
    """Generate and persist a programming proposal using the loaded Apollo model."""

    def __init__(self, model, home=None):
        self.model = model
        self.home = Path(home) if home is not None else state_dir()

    def run(self, task, team_summary="", code_graph_context=""):
        task_text = str(task)
        if not task_text.strip():
            raise ValueError("Descreva a tarefa de programação.")
        if len(task_text) > 3000:
            raise ValueError("A tarefa não pode exceder 3.000 caracteres.")
        team_text = str(team_summary)
        task_id = uuid.uuid4().hex[:12]
        directory = self.home / "agent_runs" / task_id
        directory.mkdir(parents=True, exist_ok=False)
        try:
            directory.chmod(0o700)
        except OSError:
            pass
        events = []

        def report(status, message):
            events.append({"at": time.time(), "status": status, "message": message})

        report("accepted", "Tarefa recebida pelo modelo local.")
        prompt = {
            "instructions": (
                "Você é o agente de programação da Apollo. Produza uma proposta pequena para a tarefa. "
                "Prefira Python quando a linguagem não for especificada. Explique pressupostos. "
                "Não afirme que executou testes. Retorne código e explicação curta."
            ),
            "team_state": team_text,
            "history": [],
            "code_graph": str(code_graph_context),
            "task": task_text,
        }
        report("generating", "Gerando proposta com o checkpoint Apollo local.")
        response_status = "useful_text"
        response_error = ""
        response_error_type = ""
        try:
            response = self.model.generate(prompt, max_new_tokens=192, temperature=0.0)
            report("proposal_generated", "O modelo produziu texto; nenhum código foi executado.")
        except NoUsefulResponseError as exc:
            response = ""
            response_status = "no_useful_response"
            response_error = str(exc)
            report("no_useful_response", response_error)
        except Exception as exc:
            # Preserve the original exception type/message and persist a failed run.
            response = ""
            response_status = "generation_failed"
            response_error_type = type(exc).__name__
            response_error = str(exc)
            report("generation_failed", f"{response_error_type}: {response_error}")

        artifact = directory / "proposal.md"
        body = (
            "# Proposta do agente de programação Apollo\n\n"
            f"**ID:** {task_id}\n\n**Tarefa:** {task_text}\n\n"
            f"**Checkpoint:** {self.model.checkpoint_path}\n\n"
            f"**Passo de treino:** {self.model.checkpoint_step}\n\n"
            "## Saída gerada\n\n"
            f"{response or ('Falha na geração (' + response_error_type + '): ' + response_error if response_status == 'generation_failed' else '(Sem resposta útil: o checkpoint não gerou texto nesta chamada.)')}\n\n"
            "## Estado de validação\n\n"
            "- Execução do código: **não realizada**.\n"
            "- Testes funcionais: **não realizados**.\n"
            "- Revisão humana e validação em sandbox descartável: pendentes.\n"
        )
        write_regular_file(artifact, body.encode("utf-8"), maximum_bytes=2 * 1024 * 1024)
        metadata = {
            "task_id": task_id,
            "role": "programming",
            "status": (
                "awaiting_review_and_isolated_validation" if response_status == "useful_text"
                else "no_useful_response" if response_status == "no_useful_response"
                else "generation_failed"
            ),
            "task": task_text,
            "artifact": str(artifact.resolve()),
            "checkpoint": str(self.model.checkpoint_path),
            "checkpoint_step": self.model.checkpoint_step,
            "generation": dict(self.model.last_generation),
            "prompt_context": dict(getattr(self.model, "last_prompt", {}) or {}),
            "response_status": response_status,
            "generation_error": response_error if response_status == "generation_failed" else "",
            "generation_error_type": response_error_type,
            "execution": "not_run_no_verified_sandbox",
            "functional_tests": "not_run",
            "events": events,
        }
        metadata_path = directory / "run.json"
        metadata_bytes = json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8")
        write_regular_file(metadata_path, metadata_bytes, maximum_bytes=2 * 1024 * 1024)
        return metadata
