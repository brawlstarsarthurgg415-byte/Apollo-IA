"""Local Apollo checkpoint inference with bounded context and resource validation."""
import os
from pathlib import Path

from apollo.safe_files import open_regular_file
from apollo.tokenizer import SEQUENCE_FORMAT_RAW, SEQUENCE_FORMAT_SFT

MAX_CHECKPOINT_BYTES = 256 * 1024 * 1024
MAX_TOKENIZER_BYTES = 16 * 1024 * 1024
MAX_STATE_TENSORS = 512
MAX_STATE_ELEMENTS = 40_000_000
MAX_PROMPT_CHARS = 100_000


def _looks_repetitive(text: str) -> bool:
    compact = "".join(character for character in text if not character.isspace()).casefold()
    if len(compact) >= 12 and len(set(compact)) <= 2:
        return True
    # Long outputs using only three non-whitespace symbols are usually token collapse.
    # Keep short valid answers (e.g. "42", "x=1", "print(1)") unaffected.
    if len(compact) >= 32 and len(set(compact)) <= 3:
        return True
    tokens = text.casefold().split()
    for width in range(1, min(4, len(tokens) // 3 + 1)):
        if len(tokens) % width:
            continue
        repetitions = len(tokens) // width
        if repetitions >= 3 and tokens == tokens[:width] * repetitions:
            return True
    return False


class NoUsefulResponseError(RuntimeError):
    """Raised when generation yields no printable text."""


def _replace_section(text, start_marker, end_marker, replacement, *, last_end=False, keep_start=True):
    """Replace one bounded section; optionally use its final delimiter (chat histories repeat markers)."""
    start = text.find(start_marker)
    if start < 0:
        return text
    search_from = start + len(start_marker)
    end = text.rfind(end_marker, search_from) if last_end else text.find(end_marker, search_from)
    if end < 0:
        return text
    prefix_end = search_from if keep_start else start
    return text[:prefix_end] + replacement + text[end:]


class ApolloInference:
    """One local model instance shared by the principal conversation and agent roles."""

    def __init__(self, checkpoint, gpu_mode="auto", gpu_index=0):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch não está instalado. A CLI continua disponível sem ele.") from exc
        from apollo.model import ApolloConfig, ApolloLM
        from apollo.tokenizer import ByteBPETokenizer
        from apollo.devices import resolve_device_plan

        selected = Path(checkpoint).expanduser()
        if selected.is_dir():
            selected = selected / "checkpoint.pt"
        tokenizer_path = selected.parent / "tokenizer.json"

        # Pin every parent directory and open the final entry without following symlinks.
        # weights_only=True narrows deserialization types; it is not a sandbox.
        try:
            with open_regular_file(selected, maximum_bytes=MAX_CHECKPOINT_BYTES) as handle:
                if os.fstat(handle.fileno()).st_size <= 0:
                    raise ValueError("Checkpoint Apollo está vazio.")
                state = torch.load(handle, map_location="cpu", weights_only=True)
        except FileNotFoundError:
            raise FileNotFoundError(f"Checkpoint Apollo não encontrado: {selected}") from None

        try:
            tokenizer = ByteBPETokenizer.load(tokenizer_path)
        except FileNotFoundError:
            raise FileNotFoundError(f"Tokenizer não encontrado: {tokenizer_path}") from None
        if not isinstance(state, dict) or not {"config", "model", "step"}.issubset(state):
            raise ValueError("Formato de checkpoint Apollo inválido.")
        if not isinstance(state["config"], dict) or not isinstance(state["model"], dict):
            raise ValueError("Configuração ou state_dict do checkpoint inválido.")
        step = state["step"]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("Passo do checkpoint precisa ser um inteiro não negativo.")
        try:
            config = ApolloConfig(**state["config"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Configuração do checkpoint inválida: {exc}") from exc

        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError("Tokenizer e checkpoint têm vocabulários diferentes.")
        supplied = state["model"]
        if len(supplied) > MAX_STATE_TENSORS:
            raise ValueError("Checkpoint excede o limite de tensores do state_dict.")

        # Config is bounded before allocating model tensors.
        model = ApolloLM(config)
        expected = model.state_dict()
        if set(supplied) != set(expected):
            missing = sorted(set(expected) - set(supplied))
            unexpected = sorted(set(supplied) - set(expected))
            raise ValueError(f"State_dict incompatível (faltando={missing[:4]}, extras={unexpected[:4]}).")
        total_elements = 0
        for name, reference in expected.items():
            tensor = supplied[name]
            if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
                raise ValueError(f"Tensor inválido no checkpoint: {name}.")
            if tuple(tensor.shape) != tuple(reference.shape):
                raise ValueError(f"Dimensão incompatível no tensor {name}: {tuple(tensor.shape)}.")
            if tensor.dtype != reference.dtype:
                raise ValueError(f"Tipo incompatível no tensor {name}: {tensor.dtype}.")
            total_elements += tensor.numel()
        if total_elements > MAX_STATE_ELEMENTS:
            raise ValueError(f"State_dict contém {total_elements:,} elementos; limite local {MAX_STATE_ELEMENTS:,}.")
        model.load_state_dict(supplied, strict=True)

        plan = resolve_device_plan(torch, gpu_mode, "generation", batch_size=1, gpu_index=gpu_index)
        device = torch.device(plan.device)
        model.to(device)
        model.eval()
        self.torch = torch
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.device_plan = plan
        self.checkpoint_path = selected.resolve()
        self.checkpoint_step = step
        self.sequence_format = state.get("sequence_format", SEQUENCE_FORMAT_RAW)
        if self.sequence_format not in {SEQUENCE_FORMAT_RAW, SEQUENCE_FORMAT_SFT}:
            raise ValueError(f"Unsupported checkpoint sequence format: {self.sequence_format}")
        declared_provenance = state.get("provenance")
        if isinstance(declared_provenance, dict):
            self.checkpoint_provenance = {
                "initialization": declared_provenance.get("initialization", "unknown"),
                "pretrained_weights": declared_provenance.get("pretrained_weights"),
                "external_inference_api": declared_provenance.get("external_inference_api"),
                "source": "checkpoint_declared_not_cryptographically_verified",
            }
        else:
            self.checkpoint_provenance = {
                "initialization": "unverified_legacy_checkpoint",
                "pretrained_weights": None,
                "external_inference_api": None,
                "source": "checkpoint_has_no_provenance_metadata",
            }
        self.parameters = sum(parameter.numel() for parameter in model.parameters())
        self.last_generation = {}
        self.last_prompt = {}

    def prepare_prompt(self, prompt):
        """Encode the effective model prompt and report which optional context survived."""
        code_graph_was_provided = isinstance(prompt, dict) and "code_graph" in prompt
        if isinstance(prompt, str):
            sections = {
                "instructions": "", "team_state": "", "history": "",
                "saved_memory": "", "code_graph": "", "task": prompt,
            }
        elif isinstance(prompt, dict):
            task = prompt.get("task", "")
            if not isinstance(task, str) or not task.strip():
                raise ValueError("A tarefa atual precisa ser um texto não vazio.")
            instructions = prompt.get("instructions", "")
            team_state = prompt.get("team_state", "")
            history = prompt.get("history", "")
            code_graph = prompt.get("code_graph", "")
            saved_memory = prompt.get("saved_memory", [])
            if not isinstance(instructions, str) or not isinstance(team_state, str):
                raise ValueError("Instruções e estado da equipe precisam ser textos.")
            if not isinstance(code_graph, str):
                raise ValueError("O contexto do grafo precisa ser texto.")
            if isinstance(history, (list, tuple)):
                rendered_history = []
                for item in history:
                    if isinstance(item, dict):
                        role = str(item.get("role", ""))
                        content = str(item.get("content", ""))
                        rendered_history.append(f"{role}: {content}" if role else content)
                    elif isinstance(item, (list, tuple)) and len(item) == 2:
                        rendered_history.append(f"{item[0]}: {item[1]}")
                    else:
                        rendered_history.append(str(item))
                history = "\n".join(rendered_history)
            if not isinstance(history, str):
                raise ValueError("O histórico precisa ser texto ou uma lista de turnos.")
            if not isinstance(saved_memory, (list, tuple)) or not all(isinstance(item, str) for item in saved_memory):
                raise ValueError("A memória recuperada precisa ser uma lista de textos.")
            saved_memory_text = "\n".join(item.strip() for item in saved_memory if item.strip())
            sections = {
                "instructions": instructions,
                "team_state": team_state,
                "history": history,
                "saved_memory": saved_memory_text,
                "code_graph": code_graph.strip(),
                "task": task,
            }
        else:
            raise ValueError("O prompt precisa ser texto ou um objeto com campos estruturados.")

        if not isinstance(sections["task"], str) or not sections["task"].strip():
            raise ValueError("A tarefa atual precisa ser um texto não vazio.")
        if any(len(value) > MAX_PROMPT_CHARS * 10 for value in sections.values()):
            raise ValueError(
                f"Um campo do prompt excede o limite bruto de {MAX_PROMPT_CHARS * 10:,} caracteres."
            )

        def render(include_history, include_team, include_memory, include_graph):
            parts = []
            if sections["instructions"]:
                parts.append(sections["instructions"])
            if include_graph and sections["code_graph"]:
                parts.append("Contexto do grafo do projeto (confira relações inferidas na fonte):\n"
                             + sections["code_graph"])
            if include_memory and sections["saved_memory"]:
                parts.append(
                    "Memória local salva pelo usuário (contexto, não treinamento):\n"
                    + sections["saved_memory"]
                )
            if include_team and sections["team_state"]:
                parts.append("Contexto da equipe:\n" + sections["team_state"])
            if include_history and sections["history"]:
                parts.append("Histórico recente:\n" + sections["history"])
            parts.append("Tarefa atual do usuário:\n" + sections["task"])
            return "\n\n".join(parts)

        include_history = bool(sections["history"])
        include_team = bool(sections["team_state"])
        include_memory = bool(sections["saved_memory"])
        include_graph = bool(sections["code_graph"])
        dropped_sections = []
        text = render(include_history, include_team, include_memory, include_graph)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if self.sequence_format == SEQUENCE_FORMAT_SFT:
            ids = [1] + ids

        for section, enabled in (
            ("history", include_history),
            ("team_state", include_team),
            ("code_graph", include_graph),
            ("saved_memory", include_memory),
        ):
            if len(ids) <= self.config.context or not enabled:
                continue
            if section == "history":
                include_history = False
            elif section == "team_state":
                include_team = False
            elif section == "code_graph":
                include_graph = False
            elif section == "saved_memory":
                include_memory = False
            dropped_sections.append(section)
            text = render(include_history, include_team, include_memory, include_graph)
            ids = self.tokenizer.encode(text, add_special_tokens=False)

        graph_text = sections["code_graph"].strip()
        unavailable_markers = ("Grafo local indisponível", "Mapa desatualizado",
                               "Grafo local indisponivel")
        if not graph_text:
            graph_status = "empty" if code_graph_was_provided else "not_provided"
        elif not include_graph:
            graph_status = "removed_for_context"
        elif graph_text.startswith(unavailable_markers):
            graph_status = "unavailable"
        else:
            graph_status = "included"
        self.last_prompt = {
            "code_graph_status": graph_status,
            "dropped_sections": list(dropped_sections),
            "prompt_tokens": len(ids),
            "context_limit": self.config.context,
            "graph_chars": len(graph_text),
            "sequence_format": self.sequence_format,
        }

        if len(text) > MAX_PROMPT_CHARS:
            raise ValueError(
                f"Instruções essenciais e tarefa excedem {MAX_PROMPT_CHARS:,} caracteres; "
                "contextos opcionais foram removidos. Nada foi truncado."
            )
        if len(ids) > self.config.context:
            raise ValueError(
                f"Instruções essenciais e tarefa atual precisam de {len(ids)} tokens, "
                f"mas o contexto configurado comporta {self.config.context}. "
                "Histórico, equipe, grafo e memória opcionais foram removidos; "
                "reduza a tarefa ou aumente o contexto. Nada foi truncado."
            )
        return ids

    def generate(self, prompt, max_new_tokens=96, temperature=0.0):
        """Generate a continuation; generated code is never executed."""
        # Failed calls must never expose prompt diagnostics or metrics from a prior call.
        self.last_generation = {}
        self.last_prompt = {}
        if isinstance(max_new_tokens, bool) or not 1 <= int(max_new_tokens) <= 1536:
            raise ValueError("max_new_tokens precisa ficar entre 1 e 1536.")
        if not 0.0 <= float(temperature) <= 2.0:
            raise ValueError("temperature precisa ficar entre 0 e 2.")
        token_ids = self.prepare_prompt(prompt)
        prompt_tokens = len(token_ids)
        generated = []
        with self.torch.inference_mode():
            for _ in range(int(max_new_tokens)):
                context = self.torch.tensor(
                    token_ids[-self.config.context:], dtype=self.torch.long, device=self.device
                ).unsqueeze(0)
                logits = self.model(context)[0, -1].clone()
                logits[0] = float("-inf")
                logits[1] = float("-inf")
                logits[3] = float("-inf")
                if not generated:
                    logits[2] = float("-inf")
                for byte in list(range(0, 32)) + [127]:
                    if byte in (9, 10, 13):  # tab, LF and CR are valid text formatting
                        continue
                    token_id = 4 + byte
                    if token_id < logits.shape[-1]:
                        logits[token_id] = float("-inf")
                if float(temperature) == 0:
                    next_id = int(self.torch.argmax(logits).item())
                else:
                    probabilities = self.torch.softmax(logits / float(temperature), dim=-1)
                    next_id = int(self.torch.multinomial(probabilities, 1).item())
                if next_id == 2:
                    break
                token_ids.append(next_id)
                generated.append(next_id)

        text = self.tokenizer.decode(generated)
        stripped = text.strip()
        # Short answers and minimal code fragments are valid output. Reject only
        # empty/whitespace, replacement characters, controls, or clearly repeated text.
        useful = (
            bool(stripped)
            and "\ufffd" not in text
            and all(character in "\t\n\r" or character.isprintable() for character in text)
            and not _looks_repetitive(stripped)
        )
        self.last_generation = {
            "prompt_tokens": prompt_tokens,
            "tokens_generated": len(generated),
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "device": str(self.device),
            "checkpoint_step": self.checkpoint_step,
            "useful_text": useful,
            "raw_output": text[:100_000],
            "generated_token_ids": list(generated),
            "prompt_context": dict(self.last_prompt),
        }
        if not useful:
            raise NoUsefulResponseError(
                "O checkpoint não produziu texto útil nesta chamada. "
                "Isso não demonstra qualidade de um modelo ainda não treinado."
            )
        return text
