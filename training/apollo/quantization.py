"""CPU INT8 weight-only quantization and FP32 comparison for Apollo.

Weights are stored as signed INT8 with per-output-channel scales. The current
Transformer backend dequantizes them to FP32 in each Linear forward call;
this reduces persistent weight/checkpoint storage but is NOT an optimized
INT8 kernel and may be slower. Benchmark the actual target CPU before use.
"""
from __future__ import annotations

import copy
import io
import math
import time

import torch
from torch import nn
import torch.nn.functional as F


class Int8WeightLinear(nn.Module):
    """Linear-compatible module with INT8 weight storage and FP32 compute."""
    def __init__(self, linear: nn.Linear):
        super().__init__()
        weight = linear.weight.detach().to(dtype=torch.float32, device="cpu")
        scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        quantized = torch.round(weight / scale).clamp(-127, 127).to(torch.int8)
        self.register_buffer("qweight", quantized)
        self.register_buffer("scale", scale)
        bias = linear.bias.detach().to(dtype=torch.float32, device="cpu") if linear.bias is not None else None
        self.register_buffer("_bias", bias)
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)

    @property
    def weight(self):
        # This materializes FP32 compute weights, but does not retain a second
        # persistent FP32 copy. TransformerEncoder/MultiheadAttention expect it.
        return self.qweight.to(torch.float32) * self.scale

    @property
    def bias(self):
        return self._bias

    def forward(self, inputs):
        return F.linear(inputs, self.weight, self.bias)


def int8_weight_model(model):
    """Quantize eligible untied Linear weights; keep tied token/output embedding shared."""
    quantized = copy.deepcopy(model).to("cpu").eval()
    tied = set()
    token_embedding = getattr(quantized, "token", None)
    if token_embedding is not None and hasattr(token_embedding, "weight"):
        tied.add(token_embedding.weight.data_ptr())

    def replace(parent):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                if child.weight.data_ptr() in tied:
                    continue
                setattr(parent, name, Int8WeightLinear(child))
            else:
                replace(child)

    replace(quantized)
    return quantized


# Compatibility alias for callers from the first implementation.
dynamic_int8_model = int8_weight_model


def serialized_state_size(model) -> int:
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    return stream.tell()


def persistent_tensor_bytes(model) -> int:
    """Count unique tensor storage once, including tied embedding/output weights."""
    seen = set()
    total = 0
    for tensor in model.state_dict().values():
        if not isinstance(tensor, torch.Tensor):
            continue
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    return total


def evaluate_speed_quality(model, encoded_documents, context: int, vocab_size: int,
                           repeats: int = 1) -> dict:
    model.eval()
    pass_losses, pass_tokens, durations = [], [], []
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
            durations.append(time.perf_counter() - started)
            pass_losses.append(loss_sum / max(token_count, 1))
            pass_tokens.append(token_count)
    if not pass_tokens or not pass_tokens[0]:
        raise ValueError("Validação sem tokens para quantização.")
    mean_loss = sum(pass_losses) / len(pass_losses)
    mean_elapsed = sum(durations) / len(durations)
    token_count = min(pass_tokens)
    return {
        "mean_loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 20)),
        "serialized_state_bytes": serialized_state_size(model),
        "persistent_tensor_bytes": persistent_tensor_bytes(model),
        "elapsed_seconds_per_pass": mean_elapsed,
        "tokens_per_second": token_count / max(mean_elapsed, 1e-9),
        "tokens_evaluated": token_count,
    }


def compare_fp32_int8(model, encoded_documents, context: int, vocab_size: int,
                      repeats: int = 1) -> dict:
    """Compare FP32 and INT8-weight storage on exactly the same CPU validation tokens."""
    fp32 = copy.deepcopy(model).to("cpu").eval()
    int8 = int8_weight_model(fp32)
    fp32_metrics = evaluate_speed_quality(fp32, encoded_documents, context, vocab_size, repeats)
    int8_metrics = evaluate_speed_quality(int8, encoded_documents, context, vocab_size, repeats)
    return {
        "device": "cpu",
        "fp32": fp32_metrics,
        "int8_weight_only": int8_metrics,
        "quality_delta_mean_loss_int8_minus_fp32": (
            int8_metrics["mean_loss"] - fp32_metrics["mean_loss"]
        ),
        "speed_ratio_int8_over_fp32": (
            int8_metrics["tokens_per_second"] / max(fp32_metrics["tokens_per_second"], 1e-9)
        ),
        "persistent_memory_ratio_int8_over_fp32": (
            int8_metrics["persistent_tensor_bytes"] / max(fp32_metrics["persistent_tensor_bytes"], 1)
        ),
        "serialized_size_ratio_int8_over_fp32": (
            int8_metrics["serialized_state_bytes"] / max(fp32_metrics["serialized_state_bytes"], 1)
        ),
        "warning": (
            "INT8 weights are dequantized to FP32 for each Linear computation; "
            "persistent weights may shrink while inference may be slower. This is not an optimized INT8 kernel."
        ),
    }
