"""Local Apollo checkpoint inference. PyTorch is imported only when a model is loaded."""
from pathlib import Path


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
        tokenizer_path = selected.parent / "tokenizer.json"
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer não encontrado: {tokenizer_path}")
        state = torch.load(selected, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or "config" not in state or "model" not in state:
            raise ValueError("Formato de checkpoint Apollo inválido.")
        config = ApolloConfig(**state["config"])
        tokenizer = ByteBPETokenizer.load(tokenizer_path)
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError("Tokenizer e checkpoint têm vocabulários diferentes.")
        plan = resolve_device_plan(torch, gpu_mode, "generation", batch_size=1, gpu_index=gpu_index)
        device = torch.device(plan.device)
        model = ApolloLM(config)
        model.load_state_dict(state["model"])
        model.to(device)
        model.eval()
        self.torch = torch
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.device_plan = plan
        self.checkpoint_path = selected.resolve()
        self.checkpoint_step = int(state.get("step", 0))
        self.parameters = sum(parameter.numel() for parameter in model.parameters())
        self.last_generation = {}

    def generate(self, prompt, max_new_tokens=96, temperature=0.0):
        """Generate a continuation; this method never executes generated code."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("O prompt não pode estar vazio.")
        if len(prompt) > 12000:
            raise ValueError("Prompt excede 12.000 caracteres.")
        if not 1 <= int(max_new_tokens) <= 512:
            raise ValueError("max_new_tokens precisa ficar entre 1 e 512.")
        if not 0.0 <= float(temperature) <= 2.0:
            raise ValueError("temperature precisa ficar entre 0 e 2.")
        token_ids = self.tokenizer.encode(prompt, add_special_tokens=False) or [0]
        prompt_tokens = len(token_ids)
        generated = []
        with self.torch.inference_mode():
            for _ in range(int(max_new_tokens)):
                context = self.torch.tensor(
                    token_ids[-self.config.context:], dtype=self.torch.long, device=self.device
                ).unsqueeze(0)
                logits = self.model(context)[0, -1]
                if not generated:
                    logits = logits.clone()
                    logits[2] = float("-inf")
                if float(temperature) == 0:
                    next_id = int(self.torch.argmax(logits).item())
                else:
                    probabilities = self.torch.softmax(logits / float(temperature), dim=-1)
                    next_id = int(self.torch.multinomial(probabilities, 1).item())
                if next_id == 2:
                    break
                token_ids.append(next_id)
                generated.append(next_id)
        text = self.tokenizer.decode(generated) if generated else ""
        self.last_generation = {
            "prompt_tokens": prompt_tokens, "tokens_generated": len(generated),
            "max_new_tokens": int(max_new_tokens), "temperature": float(temperature),
            "device": str(self.device), "checkpoint_step": self.checkpoint_step,
        }
        return text
