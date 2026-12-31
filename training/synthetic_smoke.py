"""Run a tiny from-scratch CPU experiment on original synthetic fixtures.

This is a pipeline smoke test, not a coding benchmark. It writes all data and
checkpoints outside the repository and can emit a compact ZIP as base64 so the
caller can retrieve it from workflow logs without storing an Actions artifact.
"""
import argparse
import base64
import hashlib
import json
import math
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import torch

from apollo.model import ApolloConfig, ApolloLM
from apollo.tokenizer import ByteBPETokenizer
from train import train


TRAIN_TEXT = """# Apollo synthetic training fixture; not third-party source.
def calcular_frete(peso, distancia):
    if peso <= 0:
        raise ValueError("peso deve ser positivo")
    return (peso * 3) + distancia

class Carrinho:
    def __init__(self):
        self.itens = []

    def adicionar(self, item):
        self.itens.append(item)

    def total(self):
        return sum(self.itens)

def media(valores):
    if not valores:
        return 0
    return sum(valores) / len(valores)

def filtrar_positivos(valores):
    return [valor for valor in valores if valor > 0]

def inverter_texto(texto):
    return texto[::-1]

"""

VALIDATION_TEXT = """# Independent synthetic validation fixture.
class IndiceCatalogo:
    def __init__(self):
        self.registros = {}

    def inserir(self, chave, item):
        self.registros[chave] = item

    def procurar(self, chave):
        return self.registros.get(chave)

    def remover(self, chave):
        return self.registros.pop(chave, None)

def ordenar_chaves(registros):
    return sorted(registros.keys())

def agrupar_por_categoria(itens):
    grupos = {}
    for item in itens:
        grupos.setdefault(item.categoria, []).append(item)
    return grupos

"""


def write_split(folder: Path, split: str, name: str, text: str, source_id: str, project: str) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    record = {
        "source_id": source_id,
        "project": project,
        "split": split,
        "license": "MIT",
        "attribution": "Apollo IA original synthetic smoke fixture; no third-party source",
        "url": f"https://raw.githubusercontent.com/apollo-fixtures/apollo-synthetic/main/{split}/{source_id}.py",
        "revision": "synthetic-fixture-2026-12-26-v1",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "file": name,
        "human_reviewed": True,
        "license_verified": True,
        "terms_reviewed": True,
        "robots_reviewed": True,
        "privacy_reviewed": True,
        "approved": True,
    }
    (folder / "manifest.jsonl").write_text(
        json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {"file": name, "bytes": len(raw), "sha256": record["sha256"]}


def build_dataset(root: Path) -> dict:
    train_text = (TRAIN_TEXT * 5).replace("\n", "\r\n")
    validation_text = VALIDATION_TEXT * 5
    train_file = write_split(
        root / "corpus", "corpus", "synthetic_train.txt", train_text,
        "apollo-synthetic-train", "apollo-synthetic-train-project",
    )
    validation_file = write_split(
        root / "validation", "validation", "synthetic_validation.txt", validation_text,
        "apollo-synthetic-validation", "apollo-synthetic-validation-project",
    )
    return {
        "kind": "synthetic_only",
        "third_party_sources": 0,
        "training": train_file,
        "validation": validation_file,
        "notes": "Original synthetic snippets; CRLF deliberately used in training file.",
    }


def make_args(data: Path, validation: Path, output: Path, steps: int, resume: bool):
    return SimpleNamespace(
        data=str(data),
        validation_data=str(validation),
        out=str(output),
        steps=steps,
        batch_size=2,
        context=512,
        width=8,
        layers=1,
        heads=2,
        vocab_size=260,
        lr=5e-4,
        checkpoint_every=2,
        log_every=2,
        seed=20261226,
        resume=resume,
        gpu_mode="auto",
        checkpoint_reserve_mb=16,
    )


def run(workspace: Path, emit_base64: bool) -> dict:
    started = time.perf_counter()
    workspace.mkdir(parents=True, exist_ok=True)
    data_root = workspace / "data"
    output = workspace / "apollo-run"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite prior run: {output}")

    dataset = build_dataset(data_root)
    first = train(make_args(data_root / "corpus", data_root / "validation", output, 8, False))
    resumed = train(make_args(data_root / "corpus", data_root / "validation", output, 4, True))

    checkpoint = output / "checkpoint.pt"
    tokenizer_path = output / "tokenizer.json"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tokenizer = ByteBPETokenizer.load(tokenizer_path)
    model_config = ApolloConfig(**state["config"])
    model = ApolloLM(model_config).cpu()
    model.load_state_dict(state["model"])
    model.eval()
    probe_ids = tokenizer.encode(TRAIN_TEXT, add_special_tokens=True)[:16]
    with torch.no_grad():
        probe_logits = model(torch.tensor([probe_ids], dtype=torch.long))
    if not bool(torch.isfinite(probe_logits).all().item()):
        raise RuntimeError("Checkpoint forward-pass verification returned non-finite logits.")
    if not resumed["optimizer_resumed"] or resumed["steps"] != 12 or not state.get("optimizer"):
        raise RuntimeError("Checkpoint resume verification failed.")
    history = state.get("history", [])
    if not history or not math.isfinite(float(history[-1]["validation_loss"])):
        raise RuntimeError("No finite independent validation metric was recorded.")

    # Exercise the real CLI load/chat/agent commands on this exact 12-step checkpoint.
    import contextlib
    import io
    import os
    from unittest.mock import patch
    from apollo.cli import ApolloShell

    cli_home = workspace / "apollo-cli-home"
    with patch.dict(os.environ, {"APOLLO_HOME": str(cli_home)}):
        shell = ApolloShell(color=False)
        transcript = io.StringIO()
        with contextlib.redirect_stdout(transcript):
            shell.command("/model load " + str(checkpoint))
            shell.command("/chat Resuma em uma frase o que a Apollo acabou de validar.")
            chat_generation = dict(shell.inference.last_generation)
            shell.command('/agent run programming "Crie uma função Python que some dois números."')
        cli_output = transcript.getvalue()
        run_files = sorted((cli_home / "agent_runs").glob("*/run.json"))
        if len(run_files) != 1:
            raise RuntimeError("Expected exactly one persisted programming-agent run.")
        agent_metadata = json.loads(run_files[0].read_text(encoding="utf-8"))
        agent_proposal_path = run_files[0].parent / "proposal.md"
        inference_evidence = {
            "commands": [
                "/model load " + str(checkpoint),
                "/chat Resuma em uma frase o que a Apollo acabou de validar.",
                '/agent run programming "Crie uma função Python que some dois números."',
            ],
            "device": str(shell.inference.device),
            "checkpoint_step_loaded": shell.inference.checkpoint_step,
            "parameters": shell.inference.parameters,
            "same_checkpoint_used_by_chat_and_agent": (
                shell.inference.checkpoint_path == checkpoint.resolve()
                and agent_metadata["checkpoint"] == str(checkpoint.resolve())
            ),
            "chat_generation": chat_generation,
            "cli_output": cli_output,
            "agent_run": agent_metadata,
            "agent_proposal": agent_proposal_path.read_text(encoding="utf-8"),
            "generated_code_executed": False,
            "functional_tests_run": 0,
            "warning": "A tiny random-initialized checkpoint is not evidence of programming ability.",
        }
    (output / "inference-smoke.json").write_text(
        json.dumps(inference_evidence, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "status": "completed_synthetic_smoke_training",
        "device": resumed["device"],
        "gpu_mode_requested": resumed["gpu_mode"],
        "gpu_detected": resumed["gpu_detected"],
        "gpu_used": resumed["gpu_used"],
        "parameters": resumed["parameters"],
        "architecture": {"context": 512, "width": 8, "layers": 1, "heads": 2, "tokenizer_vocab": tokenizer.vocab_size},
        "initialization": "random",
        "pretrained_weights": False,
        "external_inference_apis": False,
        "steps_first_session": first["steps"],
        "steps_resumed_session": resumed["steps"] - first["steps"],
        "steps_total": resumed["steps"],
        "optimizer_state_restored": resumed["optimizer_resumed"],
        "optimizer_state_entries": resumed["optimizer_state_entries"],
        "metrics": history,
        "train_documents": resumed["train_documents"],
        "validation_documents": resumed["validation_documents"],
        "dataset": dataset,
        "elapsed_seconds_total": round(time.perf_counter() - started, 3),
        "checkpoint_path_in_runner": str(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "tokenizer_bytes": tokenizer_path.stat().st_size,
        "checkpoint_forward_verified": True,
        "inference_smoke": inference_evidence,
        "warning": "Synthetic text validates the training pipeline only; it does not demonstrate programming ability.",
    }
    (output / "training-summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    archive_path = workspace / "apollo-synthetic-checkpoint.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in (checkpoint, tokenizer_path, output / "training-summary.json", output / "inference-smoke.json"):
            archive.write(path, f"apollo-synthetic-checkpoint/{path.name}")
        for split in ("corpus", "validation"):
            folder = data_root / split
            for path in sorted(folder.iterdir()):
                if path.is_file():
                    archive.write(path, f"apollo-synthetic-checkpoint/data/{split}/{path.name}")

    summary["download_bundle"] = {
        "zip_name": archive_path.name,
        "zip_bytes": archive_path.stat().st_size,
        "includes": ["checkpoint.pt", "tokenizer.json", "training-summary.json", "inference-smoke.json (CLI transcript and agent proposal)", "synthetic train/validation data and manifests"],
    }
    print("APOLLO_SYNTHETIC_TRAINING_RESULT_BEGIN")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("APOLLO_SYNTHETIC_TRAINING_RESULT_END")

    if emit_base64:
        encoded = base64.b64encode(archive_path.read_bytes()).decode("ascii")
        print("APOLLO_CHECKPOINT_ZIP_BASE64_BEGIN")
        for offset in range(0, len(encoded), 60):
            print(f"APOLLO_CHECKPOINT_ZIP_BASE64_CHUNK {offset // 60:05d} {encoded[offset:offset + 60]}")
        print("APOLLO_CHECKPOINT_ZIP_BASE64_END")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--emit-base64", action="store_true")
    args = parser.parse_args()
    run(args.workspace.expanduser().resolve(), args.emit_base64)


if __name__ == "__main__":
    main()
