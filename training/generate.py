"""Local generation from Apollo random-init checkpoints; no external inference API."""
import argparse
from pathlib import Path

import torch

from apollo.model import ApolloConfig, ApolloLM
from apollo.tokenizer import ByteBPETokenizer
from apollo.devices import resolve_device_plan, print_device_plan
from apollo.runtime import load_config
from apollo.quantization import dynamic_int8_model


def main():
    parser = argparse.ArgumentParser(description="Generate with a locally trained Apollo checkpoint.")
    parser.add_argument("--checkpoint", default="runs/apollo-small/checkpoint.pt")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--gpu-mode", choices=("auto", "one", "two"), default=None)
    parser.add_argument("--precision", choices=("fp32", "int8-weight-only", "int8-dynamic"), default="fp32")
    args = parser.parse_args()
    if not 1 <= args.tokens <= 512:
        raise SystemExit("tokens must be between 1 and 512")
    if args.temperature <= 0:
        raise SystemExit("temperature must be positive")

    mode = args.gpu_mode or load_config().get("gpu_mode", "auto")
    plan = resolve_device_plan(torch, mode, "generation", batch_size=1)
    if args.precision in {"int8-weight-only", "int8-dynamic"}:
        print("Precisão: INT8 weight-only (armazenamento); cálculo desquantizado em FP32 na CPU.")
        print("GPUs detectadas: " + ("; ".join(plan.detected) if plan.detected else "nenhuma compatível"))
        print("GPUs em uso: nenhuma; esta implementação INT8 executa em CPU.")
        if plan.warning:
            print("AVISO GPU: " + plan.warning)
        if plan.detected:
            print("AVISO PRECISÃO: INT8 weight-only não usa kernels CUDA/ROCm/MPS aqui; alternativa: --precision fp32 para usar uma GPU.")
        device = torch.device("cpu")
    else:
        print_device_plan(plan, "geração autoregressiva")
        device = torch.device(plan.device)

    checkpoint_path = Path(args.checkpoint).expanduser()
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint não encontrado: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = ApolloConfig(**state["config"])
    tokenizer_path = checkpoint_path.parent / "tokenizer.json"
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    model = ApolloLM(config)
    model.load_state_dict(state["model"])
    model.eval()
    if args.precision == "int8-dynamic":
        model = dynamic_int8_model(model)
    else:
        model = model.to(device)

    token_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    if not token_ids:
        token_ids = [0]
    with torch.no_grad():
        for _ in range(args.tokens):
            context = torch.tensor(token_ids[-config.context:], dtype=torch.long, device=device).unsqueeze(0)
            logits = model(context)[0, -1] / args.temperature
            next_id = int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())
            token_ids.append(next_id)
            if next_id == 2:
                break
    print("\nResposta experimental da Apollo (modelo local, sem garantia de qualidade):")
    print(tokenizer.decode(token_ids))


if __name__ == "__main__":
    main()
