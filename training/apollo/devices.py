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
            "requested_mode": self.requested_mode,
            "backend": self.backend,
            "device": self.device,
            "detected": list(self.detected),
            "used": list(self.used),
            "device_ids": list(self.device_ids),
            "data_parallel": self.data_parallel,
            "warning": self.warning,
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
            backend = "rocm" if getattr(getattr(torch_module, "version", None), "hip", None) else "cuda"
            for index in range(cuda_count):
                try:
                    name = torch_module.cuda.get_device_name(index)
                except Exception:
                    name = f"GPU CUDA/ROCm {index}"
                detected.append(f"{backend}:{index} — {name}")
        elif getattr(getattr(torch_module, "backends", None), "mps", None) is not None:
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


def resolve_device_plan(torch_module, mode: str = "auto", operation: str = "training",
                       batch_size: int = 1) -> DevicePlan:
    """Choose supported devices; never implies that VRAM from devices is pooled."""
    mode = str(mode or "auto").lower()
    if mode not in {"auto", "one", "two"}:
        raise ValueError("gpu mode must be auto, one or two")
    info = detect_accelerators(torch_module)
    backend = info["backend"]
    detected = list(info["devices"])
    warning = None
    ids: list[int] = []
    used: list[str] = []
    use_dp = False

    if backend in {"cuda", "rocm"} and info["cuda_count"] > 0:
        count = info["cuda_count"]
        if mode == "two":
            if operation != "training":
                warning = ("Duas GPUs não são compatíveis com esta geração autoregressiva de uma única sequência; "
                           "alternativa: usar uma GPU ou gerar lotes independentes quando isso for implementado.")
                ids = [0]
            elif count < 2:
                warning = f"Modo duas GPUs solicitado, mas somente {count} GPU compatível foi detectada; alternativa: uma GPU."
                ids = [0]
            elif batch_size < 2:
                warning = "Modo duas GPUs solicitado, mas batch_size < 2; alternativa: aumente o batch para pelo menos 2 ou use uma GPU."
                ids = [0]
            else:
                ids = [0, 1]
                use_dp = True
        elif mode == "auto":
            if operation == "training" and count >= 2 and batch_size >= 2:
                ids = [0, 1]
                use_dp = True
            else:
                ids = [0]
                if operation == "training" and count >= 2 and batch_size < 2:
                    warning = "Auto encontrou duas GPUs, mas batch_size < 2; usando uma GPU."
                elif operation != "training" and count >= 2:
                    warning = "Auto encontrou duas GPUs; esta operação usa uma sequência e não oferece paralelismo multi-GPU. Usando GPU 0."
        else:
            ids = [0]
        used = [detected[index] for index in ids]
        device = "cuda:0"
        return DevicePlan(mode, backend, device, detected, used, ids, use_dp, warning)

    if backend == "mps":
        if mode == "two":
            warning = "Modo duas GPUs solicitado, mas PyTorch Metal expõe somente um dispositivo MPS; alternativa: uma GPU MPS."
        used = detected[:1]
        return DevicePlan(mode, backend, "mps", detected, used, [], False, warning)

    if mode == "two":
        warning = "Modo duas GPUs solicitado, mas não há duas GPUs compatíveis com PyTorch; alternativa: CPU."
    elif mode == "one":
        warning = "Modo uma GPU solicitado, mas não há GPU compatível com PyTorch; alternativa: CPU."
    else:
        warning = "Nenhuma GPU compatível com PyTorch foi detectada; usando CPU."
    return DevicePlan(mode, "cpu", "cpu", detected, [], [], False, warning)


def print_device_plan(plan: DevicePlan, operation: str) -> None:
    print(f"GPU mode solicitado: {plan.requested_mode}")
    print("GPUs detectadas: " + ("; ".join(plan.detected) if plan.detected else "nenhuma compatível com PyTorch"))
    print("GPUs em uso: " + ("; ".join(plan.used) if plan.used else "nenhuma (CPU)"))
    print(f"Operação: {operation} | dispositivo principal: {plan.device}")
    if plan.data_parallel:
        print("Paralelismo: DataParallel em duas GPUs; a VRAM não é somada automaticamente.")
    if plan.warning:
        print("AVISO GPU: " + plan.warning)
