"""CPU dynamic-int8 quantization and a reproducible FP32-vs-INT8 evaluation."""
from __future__ import annotations

import copy
import io
import math
import time
import torch
import torch.nn.functional as F


def dynamic_int8_model(model):
    """Quantize eligible Linear layers of the Apollo model for CPU inference."""
    quantize = getattr(getattr(torch, "ao", None), "quantization", None)
    if quantize is None or not hasattr(quantize, "quantize_dynamic"):
        raise RuntimeError("Esta versão do PyTorch não oferece quantize_dynamic.")
    cpu_model = copy.deepcopy(model).to("cpu").eval()
    return quantize.quantize_dynamic(cpu_model, {torch.nn.Linear}, dtype=torch.qint8)


def serialized_state_size(model) -> int:
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    return stream.tell()


def evaluate_speed_quality(model, encoded_documents, context: int, vocab_size: int,
                           repeats: int = 1) -> dict:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    elapsed_total = 0.0
    with torch.no_grad():
        for _ in range(max(1, repeats)):
            started = time.perf_counter()
            loss_sum = 0.0
            token_count = 0
            for document in encoded_documents:
                for start in range(0, len(document) - 1, context):
                    chunk = document[start:start + context + 1]
                    if len(chunk) < 2:
                        continue
                    values = torch.tensor(chunk, dtype=torch.long).unsqueeze(0)
                    logits = model(values[:, :-1])
                    labels = values[:, 1:]
                    loss = F.cross_entropy(
                        logits.reshape(-1, vocab_size), labels.reshape(-1), reduction="sum"
                    )
                    loss_sum += float(loss.item())
                    token_count += int(labels.numel())
            elapsed_total += time.perf_counter() - started
            total_loss += loss_sum
            total_tokens += token_count
    if total_tokens == 0:
        raise ValueError("Validação sem tokens para quantização.")
    mean_loss = total_loss / total_tokens
    mean_elapsed = elapsed_total / max(1, repeats)
    tokens_per_second = (total_tokens / max(1, repeats)) / max(mean_elapsed, 1e-9)
    return {
        "mean_loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 20)),
        "serialized_state_bytes": serialized_state_size(model),
        "elapsed_seconds_per_pass": mean_elapsed,
        "tokens_per_second": tokens_per_second,
        "tokens_evaluated": total_tokens // max(1, repeats),
    }


def compare_fp32_int8(model, encoded_documents, context: int, vocab_size: int,
                      repeats: int = 1) -> dict:
    """Compare both formats on the same CPU validation tokens."""
    fp32 = copy.deepcopy(model).to("cpu").eval()
    int8 = dynamic_int8_model(fp32)
    fp32_metrics = evaluate_speed_quality(fp32, encoded_documents, context, vocab_size, repeats)
    int8_metrics = evaluate_speed_quality(int8, encoded_documents, context, vocab_size, repeats)
    return {
        "device": "cpu",
        "fp32": fp32_metrics,
        "dynamic_int8": int8_metrics,
        "quality_delta_mean_loss_int8_minus_fp32": int8_metrics["mean_loss"] - fp32_metrics["mean_loss"],
        "speed_ratio_int8_over_fp32": int8_metrics["tokens_per_second"] / max(fp32_metrics["tokens_per_second"], 1e-9),
        "memory_ratio_int8_over_fp32": int8_metrics["serialized_state_bytes"] / max(fp32_metrics["serialized_state_bytes"], 1),
        "warning": "Resultados dependem do modelo, PyTorch e CPU; comparar em corpus/validação independentes. Quantização não garante qualidade nem aceleração.",
    }
