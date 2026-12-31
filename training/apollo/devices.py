"""Optional PyTorch accelerator detection and honest GPU selection.

This module has no top-level torch dependency, so the Termux control CLI stays light.
"""
from __future__ import annotations
from dataclasses import dataclass
import importlib.util
from typing import Any


@dataclass
class DevicePlan:
    requested_mode: str
    backend: str
    device: str
    detected: list[str]
    used: list[str]
    device_ids: list[int]
    data_parallel: bool
    warning: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested_mode": self.requested_mode, "backend": self.backend,
            "device": self.device, "detected": list(self.detected),
            "used": list(self.used), "device_ids": list(self.device_ids),
            "data_parallel": self.data_parallel, "warning": self.warning,
        }


def optional_torch():
    """Import torch only when installed; never make it a Termux CLI requirement."""
    if importlib.util.find_spec("torch") is None:
        return None
    try:
        import torch
        return torch
    except Exception:
        return None


def detect_accelerators(torch_module=None) -> dict[str, Any]:
    torch_module = torch_module if torch_module is not None else optional_torch()
    detected: list[str] = []
    backend = "cpu"
    cuda_count = 0
    if torch_module is None:
        return {
            "backend": backend, "cuda_count": 0, "devices": detected,
            "torch_available": False,
            "note": "PyTorch não está instalado/importável; nenhum acelerador de inferência foi validado.",
        }
    try:
        if torch_module.cuda.is_available():
            cuda_count = int(torch_module.cuda.device_count())
            if cuda_count > 0:
                backend = "rocm" if getattr(getattr(torch_module, "version", None), "hip", None) else "cuda"
                for index in range(cuda_count):
                    try:
                        name = torch_module.cuda.get_device_name(index)
                    except Exception:
                        name = f"GPU CUDA/ROCm {index}"
                    detected.append(f"{backend}:{index} — {name}")
        if cuda_count == 0 and getattr(getattr(torch_module, "backends", None), "mps", None) is not None:
            if torch_module.backends.mps.is_available():
                backend = "mps"
                detected.append("mps:0 — Apple Metal")
    except Exception as exc:
        return {
            "backend": "cpu", "cuda_count": 0, "devices": [],
            "torch_available": True,
            "note": f"Falha ao consultar aceleradores PyTorch: {type(exc).__name__}",
        }
    return {
        "backend": backend, "cuda_count": cuda_count, "devices": detected,
        "torch_available": True,
        "note": "Detecção limitada a aceleradores reconhecidos pelo PyTorch neste ambiente.",
    }


def _primary_and_pair(count: int, primary_index: int) -> list[int]:
    """Return the selected primary GPU followed by one other distinct GPU."""
    secondary = next(index for index in range(count) if index != primary_index)
    return [primary_index, secondary]


def resolve_device_plan(torch_module, mode: str = "auto", operation: str = "training",
                        batch_size: int = 1, gpu_index: int = 0) -> DevicePlan:
    """Choose a primary accelerator by index; never implies that VRAM is pooled."""
    mode = str(mode or "auto").lower()
    if mode not in {"auto", "one", "two"}:
        raise ValueError("gpu mode must be auto, one or two")
    try:
        gpu_index = int(gpu_index)
    except (TypeError, ValueError) as exc:
        raise ValueError("gpu_index must be a non-negative integer") from exc
    if gpu_index < 0:
        raise ValueError("gpu_index must be a non-negative integer")

    info = detect_accelerators(torch_module)
    backend, detected = info["backend"], list(info["devices"])
    if backend in {"cuda", "rocm"} and info["cuda_count"] > 0:
        count = info["cuda_count"]
        if gpu_index >= count:
            warning = (
                f"GPU index {gpu_index} foi solicitado, mas só existem índices 0..{count - 1}; "
                "usando CPU para não selecionar outra GPU silenciosamente."
            )
            return DevicePlan(mode, "cpu", "cpu", detected, [], [], False, warning)

        warning = None
        if mode == "one":
            ids = [gpu_index]
        elif mode == "two":
            if operation != "training":
                ids = [gpu_index]
                warning = (
                    "Duas GPUs foram solicitadas, mas esta operação não distribui o modelo entre placas; "
                    f"usando somente a GPU {gpu_index}."
                )
            elif count < 2:
                ids = [gpu_index]
                warning = f"Modo duas GPUs solicitado, mas só há uma GPU compatível; usando a GPU {gpu_index}."
            elif batch_size < 2:
                ids = [gpu_index]
                warning = f"Modo duas GPUs solicitado, mas batch_size < 2; usando somente a GPU {gpu_index}."
            else:
                ids = _primary_and_pair(count, gpu_index)
        elif operation == "training" and count >= 2 and batch_size >= 2:
            ids = _primary_and_pair(count, gpu_index)
        else:
            ids = [gpu_index]
            if operation == "training" and count >= 2 and batch_size < 2:
                warning = f"Auto encontrou várias GPUs, mas batch_size < 2; usando somente a GPU {gpu_index}."
            elif operation != "training" and count >= 2:
                warning = (
                    "Auto encontrou várias GPUs; esta operação usa uma única sequência/modelo. "
                    f"Usando GPU {gpu_index}."
                )
        used = [detected[index] for index in ids]
        return DevicePlan(mode, backend, f"cuda:{ids[0]}", detected, used, ids, len(ids) == 2, warning)

    if backend == "mps":
        if gpu_index != 0:
            warning = f"Índice GPU {gpu_index} indisponível no backend MPS; usando CPU."
            return DevicePlan(mode, "cpu", "cpu", detected, [], [], False, warning)
        warning = "Modo duas GPUs solicitado, mas MPS expõe somente um dispositivo; usando MPS." if mode == "two" else None
        return DevicePlan(mode, backend, "mps", detected, detected[:1], [], False, warning)

    if mode == "two":
        warning = "Modo duas GPUs solicitado, mas não há duas GPUs compatíveis; usando CPU."
    elif mode == "one":
        warning = f"Modo uma GPU (índice {gpu_index}) solicitado, mas ela não está disponível; usando CPU."
    else:
        warning = "Nenhuma GPU compatível com PyTorch foi detectada; usando CPU."
    return DevicePlan(mode, "cpu", "cpu", detected, [], [], False, warning)


def print_device_plan(plan: DevicePlan, operation: str) -> None:
    print(f"GPU mode solicitado: {plan.requested_mode}")
    print("GPUs detectadas: " + ("; ".join(plan.detected) if plan.detected else "nenhuma compatível com PyTorch"))
    print("GPUs em uso: " + ("; ".join(plan.used) if plan.used else "nenhuma (CPU)"))
    print(f"Operação: {operation} | dispositivo principal: {plan.device}")
    if plan.device.startswith("cuda:"):
        print(f"Índice da GPU principal: {plan.device.split(':', 1)[1]}")
    if plan.data_parallel:
        print(f"Paralelismo: DataParallel com device_ids={plan.device_ids}; a VRAM não é somada automaticamente.")
    if plan.warning:
        print("AVISO GPU: " + plan.warning)
