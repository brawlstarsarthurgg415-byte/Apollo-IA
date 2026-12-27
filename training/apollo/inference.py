"""Local Apollo checkpoint inference with bounded context and resource validation."""
from pathlib import Path

MAX_CHECKPOINT_BYTES = 256 * 1024 * 1024
MAX_TOKENIZER_BYTES = 16 * 1024 * 1024
MAX_STATE_TENSORS = 512
MAX_STATE_ELEMENTS = 40_000_000
MAX_PROMPT_CHARS = 100_000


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
        if not selected.is_file():
            raise FileNotFoundError(f"Checkpoint Apollo não encontrado: {selected}")
        size = selected.stat().st_size
        if size <= 0 or size > MAX_CHECKPOINT_BYTES:
            raise ValueError(f"Checkpoint tem {size:,} bytes; limite local permitido: {MAX_CHECKPOINT_BYTES:,}.")
        tokenizer_path = selected.parent / "tokenizer.json"
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer não encontrado: {tokenizer_path}")
        if tokenizer_path.stat().st_size > MAX_TOKENIZER_BYTES:
            raise ValueError("Tokenizer excede o limite local de 16 MiB.")

        # weights_only=True narrows deserialization types; it is not a sandbox.
        state = torch.load(selected, map_location="cpu", weights_only=True)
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

        tokenizer = ByteBPETokenizer.load(tokenizer_path)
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
        self.parameters = sum(parameter.numel() for parameter in model.parameters())
        self.last_generation = {}

    def prepare_prompt(self, prompt):
        """Keep instructions and current task; drop history, then team state, only under pressure."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("O prompt não pode estar vazio.")
        if len(prompt) > MAX_PROMPT_CHARS * 10:
            raise ValueError(
                f"Prompt bruto excede o limite de segurança de {MAX_PROMPT_CHARS * 10:,} caracteres."
            )

        text = prompt
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > self.config.context:
            # New prompt format has a unique task delimiter. Legacy format used
            # repeated "Usuário:" markers, so remove through the LAST one.
            task_marker = "\nTAREFA ATUAL:"
            history_end = task_marker if task_marker in text else "\nUsuário:"
            text = _replace_section(
                text, "HISTÓRICO RECENTE:\n", history_end, "",
                last_end=True, keep_start=False,
            )
            ids = self.tokenizer.encode(text, add_special_tokens=False)

        if len(ids) > self.config.context:
            text = _replace_section(
                text, "ESTADO DA EQUIPE:\n", "\nHISTÓRICO RECENTE:", "",
                keep_start=False,
            )
            text = _replace_section(
                text, "Resumo da equipe (pode estar incompleto):\n", "\nTarefa:", "",
                keep_start=False,
            )
            ids = self.tokenizer.encode(text, add_special_tokens=False)

        if len(text) > MAX_PROMPT_CHARS:
            raise ValueError(
                f"Pedido essencial excede {MAX_PROMPT_CHARS:,} caracteres após remover histórico/resumo; "
                "reduza a tarefa. Nada foi truncado."
            )
        if len(ids) > self.config.context:
            raise ValueError(
                f"Instruções essenciais e tarefa atual precisam de {len(ids)} tokens, "
                f"mas o contexto configurado comporta {self.config.context}. "
                "Histórico e estado da equipe foram removidos; reduza a tarefa ou aumente o contexto. "
                "Nada foi truncado."
            )
        return ids

    def generate(self, prompt, max_new_tokens=96, temperature=0.0):
        """Generate a continuation; generated code is never executed."""
        if isinstance(max_new_tokens, bool) or not 1 <= int(max_new_tokens) <= 512:
            raise ValueError("max_new_tokens precisa ficar entre 1 e 512.")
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
        words = [
            token for token in stripped.split()
            if any(character.isalnum() for character in token)
        ]
        readable = bool(stripped) and len(words) >= 3
        if len(stripped) >= 24 and len(set(stripped)) <= 2:
            readable = False
        useful = readable and "\ufffd" not in text and all(
            character in "\t\n\r" or character.isprintable() for character in text
        )
        self.last_generation = {
            "prompt_tokens": prompt_tokens,
            "tokens_generated": len(generated),
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "device": str(self.device),
            "checkpoint_step": self.checkpoint_step,
            "useful_text": useful,
        }
        if not useful:
            raise NoUsefulResponseError(
                "O checkpoint não produziu texto útil nesta chamada. "
                "Isso não demonstra qualidade de um modelo ainda não treinado."
            )
        return text
