"""Evaluate an Apollo checkpoint only on an independent validation directory."""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from apollo.model import ApolloConfig, ApolloLM
from apollo.tokenizer import ByteBPETokenizer, SEQUENCE_FORMAT_SFT
from apollo.devices import resolve_device_plan, print_device_plan
from apollo.runtime import load_config
from train import encode_documents, fingerprint, validate_split



MAX_PERPLEXITY_MEAN_LOSS = 20.0


def perplexity_from_mean_loss(mean_loss: float) -> tuple[float | None, str, str]:
    """Avoid silently capping perplexity when exp(mean_loss) is over the safe limit."""
    value = float(mean_loss)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Validation mean loss must be finite and non-negative.")
    if value > MAX_PERPLEXITY_MEAN_LOSS:
        return (
            None,
            "not_reported_above_limit",
            f"Mean loss exceeds {MAX_PERPLEXITY_MEAN_LOSS:g}; perplexity is omitted rather than saturated.",
        )
    return math.exp(value), "reported", ""



def evaluate(data_dir, validation_dir, checkpoint, gpu_mode="auto", gpu_index=0):
    train_docs, val_docs = validate_split(data_dir, validation_dir)
    plan = resolve_device_plan(torch, gpu_mode, "evaluation", batch_size=1, gpu_index=gpu_index)
    print_device_plan(plan, "avaliação sequencial")
    device = torch.device(plan.device)
    checkpoint_path = Path(checkpoint)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if state.get("train_fingerprint") != fingerprint(train_docs):
        raise ValueError("Training dataset differs from checkpoint.")
    if state.get("validation_fingerprint") != fingerprint(val_docs):
        raise ValueError("Validation dataset differs from checkpoint.")
    config = ApolloConfig(**state["config"])
    tokenizer = ByteBPETokenizer.load(checkpoint_path.parent / "tokenizer.json")
    sft_format = state.get("sequence_format") == SEQUENCE_FORMAT_SFT
    val_ids = encode_documents(tokenizer, val_docs, config.context, "Validation", sft_format=sft_format)
    model = ApolloLM(config).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for document in val_ids:
            for start in range(0, len(document) - 1, config.context):
                chunk = document[start:start + config.context + 1]
                if len(chunk) < 2:
                    continue
                values = torch.tensor(chunk, dtype=torch.long, device=device).unsqueeze(0)
                logits = model(values[:, :-1])
                labels = values[:, 1:]
                count = labels.numel()
                loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), labels.reshape(-1), reduction="sum")
                total_loss += float(loss.item())
                total_tokens += count
    if total_tokens == 0:
        raise ValueError("Independent validation set contains no evaluable tokens.")
    mean_loss = total_loss / total_tokens
    perplexity, perplexity_status, perplexity_note = perplexity_from_mean_loss(mean_loss)
    result = {
        "tokens_evaluated": total_tokens,
        "mean_loss": mean_loss,
        "perplexity": perplexity,
        "perplexity_status": perplexity_status,
        "perplexity_note": perplexity_note,
        "checkpoint_step": int(state["step"]),
        "validation_documents": len(val_docs),
        "gpu_index_requested": gpu_index,
        "gpu_primary_index": plan.device_ids[0] if plan.device_ids else None,
        "gpu_detected": plan.detected,
        "gpu_used": plan.used,
        "gpu_warning": plan.warning,
        "warning": "Perplexity is not a coding benchmark and cannot establish code-generation quality.",
    }
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/corpus")
    parser.add_argument("--validation-data", default="data/validation")
    parser.add_argument("--checkpoint", default="runs/apollo-small/checkpoint.pt")
    parser.add_argument("--gpu-mode", choices=("auto", "one", "two"), default=None)
    parser.add_argument("--gpu-index", type=int, default=None,
                        help="Primary GPU index (e.g. 0 or 1).")
    args = parser.parse_args()
    try:
        saved_config = load_config()
        evaluate(args.data, args.validation_data, args.checkpoint,
                 args.gpu_mode or saved_config.get("gpu_mode", "auto"),
                 args.gpu_index if args.gpu_index is not None else int(saved_config.get("gpu_index", 0)))
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Evaluation refused: {exc}") from exc


if __name__ == "__main__":
    main()
