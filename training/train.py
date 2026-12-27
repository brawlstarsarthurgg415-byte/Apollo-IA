"""Train Apollo's randomly initialized decoder on explicitly separated datasets."""
import argparse
import hashlib
import json
import math
import os
import shutil
import time
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from apollo.model import ApolloConfig, ApolloLM
from apollo.tokenizer import ByteBPETokenizer
from apollo.dataset import ALLOWED_LICENSES
from apollo.devices import resolve_device_plan, print_device_plan
from apollo.runtime import load_config


def load_texts(folder: str | Path) -> list[tuple[str, str, str]]:
    """Read UTF-8 text without following symlinks or escaping the authorized root."""
    root = Path(folder).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Dataset directory not found: {root}")
    paths = []
    for current, directory_names, file_names in os.walk(root, followlinks=False):
        base = Path(current)
        for directory_name in list(directory_names):
            candidate = base / directory_name
            if candidate.is_symlink():
                raise ValueError("Dataset contains a symbolic-link directory; refusing paths outside the authorized root.")
        directory_names.sort()
        for file_name in sorted(file_names):
            candidate = base / file_name
            if candidate.suffix.lower() != ".txt":
                continue
            if candidate.is_symlink():
                raise ValueError("Dataset contains a symbolic-link file; refusing paths outside the authorized root.")
            resolved = candidate.resolve(strict=True)
            if resolved != root and root not in resolved.parents:
                raise ValueError("Dataset file resolves outside the authorized root; refusing to read it.")
            paths.append(candidate)
    items: list[tuple[str, str, str]] = []
    for path in sorted(paths):
        raw = path.read_bytes()
        if len(raw) > 20_000_000:
            raise ValueError(f"Dataset file exceeds 20 MB limit: {path}")
        text = raw.decode("utf-8", errors="strict")
        if text.strip():
            items.append((path.relative_to(root).as_posix(), text, hashlib.sha256(raw).hexdigest()))
    if not items:
        raise ValueError(f"No non-empty UTF-8 .txt files found in {root}")
    return items


def _manifest_sources(folder: Path, documents: list[tuple[str, str, str]]) -> set[str]:
    manifest = folder / "manifest.jsonl"
    if not manifest.is_file():
        raise ValueError(f"Required provenance manifest is missing: {manifest}")
    expected = {name: (text, raw_sha256) for name, text, raw_sha256 in documents}
    seen_files: set[str] = set()
    ids: set[str] = set()
    lines = manifest.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Provenance manifest is empty: {manifest}")
    required = ("source_id", "project", "split", "license", "attribution", "url", "revision", "sha256", "file")
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid manifest JSON at {manifest}:{line_number}") from exc
        missing = [key for key in required if not str(row.get(key, "")).strip()]
        if missing:
            raise ValueError(f"Incomplete manifest at {manifest}:{line_number}; missing: {', '.join(missing)}")
        if row.get("license") not in ALLOWED_LICENSES:
            raise ValueError(f"License is not in the Apollo allowlist at {manifest}:{line_number}")
        if row.get("human_reviewed") is not True:
            raise ValueError(f"Manifest source is not marked as human-reviewed: {manifest}:{line_number}")
        if row["split"] != folder.name:
            raise ValueError(f"Manifest split mismatch at {manifest}:{line_number}")
        filename = str(row["file"])
        if Path(filename).is_absolute() or ".." in Path(filename).parts or filename not in expected:
            raise ValueError(f"Manifest file path is invalid or absent from split: {filename}")
        if filename in seen_files:
            raise ValueError(f"Duplicate manifest entry for file: {filename}")
        if row["sha256"] != expected[filename][1]:
            raise ValueError(f"Manifest SHA-256 mismatch for original file bytes: {filename}")
        seen_files.add(filename)
        ids.add(f"source_id:{row['source_id']}")
        ids.add(f"project:{row['project']}")
    missing_files = set(expected) - seen_files
    if missing_files:
        raise ValueError("Manifest does not cover every dataset file: " + ", ".join(sorted(missing_files)[:5]))
    return ids


def _simhash(text: str) -> int | None:
    tokens = text.casefold().split()
    if len(tokens) < 8:
        return None
    total = len(tokens) - 4
    stride = max(1, total // 512)
    weights = [0] * 64
    for start in range(0, total, stride):
        shingle = "\x1f".join(tokens[start:start + 5]).encode("utf-8")
        value = int.from_bytes(hashlib.blake2b(shingle, digest_size=8).digest(), "big")
        for bit in range(64):
            weights[bit] += 1 if value & (1 << bit) else -1
    return sum((1 << bit) for bit, weight in enumerate(weights) if weight >= 0)


def _near_duplicate_candidates(train_docs: list[tuple[str, str, str]],
                                val_docs: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
    indexed: dict[tuple[int, int], list[tuple[str, int]]] = {}
    for name, text, _ in train_docs:
        signature = _simhash(text)
        if signature is None:
            continue
        for band in range(4):
            key = (band, (signature >> (band * 16)) & 0xFFFF)
            indexed.setdefault(key, []).append((name, signature))
    matches = []
    for val_name, text, _ in val_docs:
        signature = _simhash(text)
        if signature is None:
            continue
        candidates: dict[str, int] = {}
        for band in range(4):
            key = (band, (signature >> (band * 16)) & 0xFFFF)
            for train_name, train_signature in indexed.get(key, []):
                candidates[train_name] = train_signature
        for train_name, train_signature in candidates.items():
            if (signature ^ train_signature).bit_count() <= 3:
                matches.append((train_name, val_name))
    return matches



def _evaluation_overlap_candidates(documents):
    """Flag exact or high-overlap text reuse of held-out task prompts in one split."""
    task_path = Path(__file__).resolve().parent / "evaluation" / "code_tasks.jsonl"
    if not task_path.is_file():
        return []
    tasks = []
    for line_number, line in enumerate(task_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") != "evaluation" or not row.get("prompt"):
            raise ValueError(f"Invalid held-out evaluation task at {task_path}:{line_number}")
        criteria = row.get("acceptance_criteria", [])
        task_text = " ".join([row["prompt"]] + [str(item) for item in criteria])
        tokens = re.findall(r"\w+", task_text.casefold())
        shingles = {
            " ".join(tokens[index:index + 5])
            for index in range(max(0, len(tokens) - 4))
        }
        tasks.append((str(row.get("task_id", line_number)), " ".join(tokens), shingles))

    matches = []
    for filename, text, _raw_sha in documents:
        normalized = " ".join(re.findall(r"\w+", text.casefold()))
        for task_id, task_text, shingles in tasks:
            if task_text and task_text in normalized:
                matches.append((filename, task_id, 1.0))
                continue
            if not shingles:
                continue
            covered = sum(1 for shingle in shingles if shingle in normalized)
            ratio = covered / len(shingles)
            if ratio >= 0.80:
                matches.append((filename, task_id, ratio))
    return matches


def validate_split(train_dir: str | Path, validation_dir: str | Path):
    train_root = Path(train_dir).expanduser().resolve()
    val_root = Path(validation_dir).expanduser().resolve()
    if train_root == val_root or train_root in val_root.parents or val_root in train_root.parents:
        raise ValueError("Training and validation directories must be separate and must not contain one another.")
    if not val_root.exists() or not val_root.is_dir():
        raise ValueError(f"Validation dataset directory not found: {val_root}. Create an independent validation split.")
    train_docs = load_texts(train_root)
    val_docs = load_texts(val_root)

    train_hashes = {raw_sha256 for _, _, raw_sha256 in train_docs}
    train_text_hashes = {hashlib.sha256(text.encode("utf-8")).hexdigest() for _, text, _ in train_docs}
    repeated = [name for name, text, raw_sha256 in val_docs
                if raw_sha256 in train_hashes or hashlib.sha256(text.encode("utf-8")).hexdigest() in train_text_hashes]
    if repeated:
        raise ValueError("Validation data duplicates training content: " + ", ".join(repeated[:5]))

    train_sources = _manifest_sources(train_root, train_docs)
    val_sources = _manifest_sources(val_root, val_docs)
    overlap = train_sources & val_sources
    if overlap:
        raise ValueError("The same source/project appears in both splits: " + ", ".join(sorted(overlap)[:5]))

    near = _near_duplicate_candidates(train_docs, val_docs)
    if near:
        pairs = [f"{train_name} ↔ {val_name}" for train_name, val_name in near[:5]]
        raise ValueError("Potential near-duplicate content between training and validation: " + ", ".join(pairs))

    for split_name, split_docs in (("training", train_docs), ("validation", val_docs)):
        held_out_overlap = _evaluation_overlap_candidates(split_docs)
        if held_out_overlap:
            details = [
                f"{filename} ↔ {task_id} ({ratio:.0%} textual overlap)"
                for filename, task_id, ratio in held_out_overlap[:5]
            ]
            raise ValueError(
                f"Potential textual overlap with held-out evaluation task(s) in {split_name}: "
                + ", ".join(details)
                + ". Text comparison is only a heuristic and cannot rule out semantic leakage; "
                "review projects and content manually."
            )
    return train_docs, val_docs


def encode_documents(tok: ByteBPETokenizer, documents, context: int, label: str) -> list[list[int]]:
    encoded = [tok.encode(text, add_special_tokens=False) for _, text, _ in documents]
    encoded = [ids for ids in encoded if len(ids) >= context + 1]
    if not encoded:
        raise ValueError(f"{label} split is too small: at least one independent .txt file needs {context + 1} tokens.")
    return encoded


def batch(documents: list[list[int]], size: int, ctx: int, device: torch.device):
    usable = [doc for doc in documents if len(doc) >= ctx + 1]
    if not usable:
        raise ValueError(f"No document contains enough tokens for context={ctx}.")
    chunks = []
    for _ in range(size):
        doc_index = int(torch.randint(0, len(usable), (1,)).item())
        doc = usable[doc_index]
        start = int(torch.randint(0, len(doc) - ctx, (1,)).item())
        chunks.append(doc[start:start + ctx + 1])
    tensor = torch.tensor(chunks, dtype=torch.long, device=device)
    return tensor[:, :-1], tensor[:, 1:]


def fingerprint(documents) -> str:
    digest = hashlib.sha256()
    for row in documents:
        name, text = row[0], row[1]
        raw_sha256 = row[2] if len(row) > 2 else hashlib.sha256(text.encode("utf-8")).hexdigest()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(raw_sha256.encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _validate_learning_rate(value: float) -> float:
    try:
        learning_rate = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Learning rate must be finite and positive.") from exc
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    return learning_rate


def _require_finite_tensor(tensor: torch.Tensor, label: str) -> None:
    if not isinstance(tensor, torch.Tensor) or not bool(torch.isfinite(tensor).all().item()):
        raise FloatingPointError(f"Non-finite {label} detected; training/checkpoint save refused.")


def _assert_finite_gradients(model: ApolloLM) -> None:
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            _require_finite_tensor(parameter.grad, f"gradient ({name})")


def _assert_finite_weights(model: ApolloLM) -> None:
    for name, parameter in model.named_parameters():
        _require_finite_tensor(parameter.detach(), f"model weight ({name})")


def _validate_checkpoint_payload(payload: dict) -> None:
    """Reject non-finite floating tensors and scalar values before serialization."""
    def visit(value, path):
        if isinstance(value, torch.Tensor):
            if value.is_floating_point() or value.is_complex():
                _require_finite_tensor(value, path)
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite value at {path}; checkpoint save refused.")
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
    visit(payload, "checkpoint")


def _estimated_checkpoint_bytes(model: ApolloLM) -> int:
    # FP32 model + two AdamW moment buffers + metadata and serialization overhead.
    params = sum(parameter.numel() for parameter in model.parameters())
    return int(params * 16 + 2 * 1024 * 1024)


def _safe_checkpoint_save(payload: dict, checkpoint_path: Path, estimated_bytes: int,
                          reserve_bytes: int) -> int:
    """Write beside the old checkpoint; keep it intact unless the new file is complete."""
    _validate_checkpoint_payload(payload)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    old_bytes = checkpoint_path.stat().st_size if checkpoint_path.exists() else 0
    free = shutil.disk_usage(checkpoint_path.parent).free
    required = estimated_bytes + old_bytes + reserve_bytes
    if free < required:
        raise OSError(
            f"Insufficient disk space for safe checkpoint: free={free} bytes, "
            f"required≈{required} bytes (new estimate + old checkpoint + reserve). "
            "The previous checkpoint was not changed."
        )
    temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        actual = temporary.stat().st_size
        # Recheck while the old file still exists and the temporary file has been written.
        free_after_write = shutil.disk_usage(checkpoint_path.parent).free
        if actual > estimated_bytes or free_after_write < old_bytes + reserve_bytes:
            raise OSError(
                f"Checkpoint safety check failed after serialization (actual={actual}, "
                f"estimate={estimated_bytes}, free={free_after_write}); old checkpoint preserved."
            )
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, checkpoint_path)
        try:
            directory_fd = os.open(checkpoint_path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
        return actual
    finally:
        if temporary.exists():
            temporary.unlink()


def train(args) -> dict:
    if min(args.steps, args.batch_size, args.context, args.width, args.layers, args.heads,
           args.checkpoint_every, args.log_every) < 1:
        raise ValueError("steps, batch-size, context, width, layers, heads, checkpoint-every and log-every must be positive.")
    args.lr = _validate_learning_rate(args.lr)
    if args.width % args.heads:
        raise ValueError("width must be divisible by heads.")

    saved_config = load_config()
    if args.gpu_mode is None:
        args.gpu_mode = saved_config.get("gpu_mode", "auto")
    if getattr(args, "gpu_index", None) is None:
        args.gpu_index = int(saved_config.get("gpu_index", 0))
    train_docs, val_docs = validate_split(args.data, args.validation_data)
    train_fp = fingerprint(train_docs)
    val_fp = fingerprint(val_docs)

    torch.manual_seed(args.seed)
    plan = resolve_device_plan(torch, args.gpu_mode, "training", args.batch_size, gpu_index=args.gpu_index)
    print_device_plan(plan, "treinamento")
    device = torch.device(plan.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    tokenizer_path = out / "tokenizer.json"
    checkpoint_path = out / "checkpoint.pt"

    if args.resume:
        if not checkpoint_path.exists() or not tokenizer_path.exists():
            raise ValueError("--resume was specified, but checkpoint.pt/tokenizer.json does not exist.")
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        tok = ByteBPETokenizer.load(tokenizer_path)
        if state.get("train_fingerprint") != train_fp or state.get("validation_fingerprint") != val_fp:
            raise ValueError("Dataset changed since checkpoint; refusing unsafe resume.")
        config = ApolloConfig(**state["config"])
        requested = {"context": args.context, "width": args.width, "layers": args.layers, "heads": args.heads}
        for name, value in requested.items():
            if getattr(config, name) != value:
                raise ValueError(f"Checkpoint {name}={getattr(config, name)} differs from requested {value}.")
    else:
        if checkpoint_path.exists():
            raise ValueError(f"Checkpoint already exists at {checkpoint_path}; use --resume or choose another --out.")
        tok = ByteBPETokenizer.train([text for _, text, _ in train_docs], args.vocab_size)
        config = ApolloConfig(tok.vocab_size, args.context, args.width, args.layers, args.heads)
        state = None

    train_ids = encode_documents(tok, train_docs, args.context, "Training")
    val_ids = encode_documents(tok, val_docs, args.context, "Validation")
    tok.save(tokenizer_path)
    base_model = ApolloLM(config).to(device)
    forward_model = (torch.nn.DataParallel(base_model, device_ids=plan.device_ids)
                     if plan.data_parallel else base_model)
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=args.lr)
    start_step = 0
    history = []
    optimizer_resumed = False
    if state is not None:
        base_model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        optimizer_resumed = True
        start_step = int(state["step"])
        history = list(state.get("history", []))
        torch.set_rng_state(state["rng"].cpu())
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            saved_rng = state["cuda_rng"]
            if isinstance(saved_rng, (list, tuple)):
                for index, rng_state in enumerate(saved_rng[:torch.cuda.device_count()]):
                    torch.cuda.set_rng_state(rng_state.cpu(), index)
            else:
                torch.cuda.set_rng_state(saved_rng.cpu(), device)
    elif checkpoint_path.exists():
        raise ValueError(f"Checkpoint already exists at {checkpoint_path}; use --resume.")

    started = time.time()
    forward_model.train()
    estimated_bytes = _estimated_checkpoint_bytes(base_model)
    reserve_bytes = max(1, int(args.checkpoint_reserve_mb)) * 1024 * 1024

    for step in range(start_step + 1, start_step + args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        x, y = batch(train_ids, args.batch_size, args.context, device)
        logits = forward_model(x)
        loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), y.reshape(-1))
        _require_finite_tensor(loss, "training loss")
        loss.backward()
        _assert_finite_gradients(base_model)
        gradient_norm = torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        _require_finite_tensor(gradient_norm, "gradient norm after clipping")
        _assert_finite_gradients(base_model)
        optimizer.step()
        _assert_finite_weights(base_model)

        if step == 1 or step % args.log_every == 0:
            forward_model.eval()
            with torch.no_grad():
                vx, vy = batch(val_ids, min(args.batch_size, 4), args.context, device)
                val_loss_tensor = F.cross_entropy(
                    forward_model(vx).reshape(-1, config.vocab_size), vy.reshape(-1)
                )
                _require_finite_tensor(val_loss_tensor, "validation loss")
                val_loss = float(val_loss_tensor.item())
            forward_model.train()
            record = {"step": step, "train_loss": float(loss.item()), "validation_loss": val_loss}
            history.append(record)
            print(json.dumps(record), flush=True)

        if step % args.checkpoint_every == 0 or step == start_step + args.steps:
            _assert_finite_gradients(base_model)
            _assert_finite_weights(base_model)
            payload = {
                "step": step, "config": config.to_dict(), "model": base_model.state_dict(),
                "optimizer": optimizer.state_dict(), "history": history,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "train_fingerprint": train_fp, "validation_fingerprint": val_fp,
                "gpu_mode": plan.requested_mode, "gpu_index_requested": args.gpu_index,
                "gpu_primary_index": plan.device_ids[0] if plan.device_ids else None,
                "gpu_backend": plan.backend,
                "gpu_detected": plan.detected, "gpu_used": plan.used,
                "optimizer_state_restored_on_resume": optimizer_resumed,
            }
            saved_bytes = _safe_checkpoint_save(payload, checkpoint_path, estimated_bytes, reserve_bytes)
            print(f"Checkpoint saved: {checkpoint_path} (step {step}, {saved_bytes} bytes)", flush=True)

    summary = {
        "status": "experimental_training_completed", "steps": start_step + args.steps,
        "device": str(device), "gpu_mode": plan.requested_mode,
        "gpu_index_requested": args.gpu_index,
        "gpu_primary_index": plan.device_ids[0] if plan.device_ids else None,
        "gpu_backend": plan.backend,
        "gpu_detected": plan.detected, "gpu_used": plan.used,
        "multi_gpu_training": plan.data_parallel, "gpu_warning": plan.warning,
        "parameters": sum(parameter.numel() for parameter in base_model.parameters()),
        "elapsed_seconds": round(time.time() - started, 3),
        "metrics": history[-1] if history else None, "initialization": "random",
        "pretrained_weights": False, "optimizer_resumed": optimizer_resumed,
        "optimizer_state_entries": len(optimizer.state),
        "validation_source": "independent_directory",
        "train_documents": len(train_docs), "validation_documents": len(val_docs),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_reserve_mb": args.checkpoint_reserve_mb,
        "warning": "A tiny smoke run does not demonstrate coding ability.",
    }
    (out / "training-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description="Train Apollo from random initialization.")
    parser.add_argument("--data", default="data/corpus")
    parser.add_argument("--validation-data", default="data/validation")
    parser.add_argument("--out", default="runs/apollo-small")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--checkpoint-reserve-mb", type=int, default=64,
                        help="Minimum free disk reserve kept after an atomic checkpoint write.")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-mode", choices=("auto", "one", "two"), default=None,
                        help="GPU selection; defaults to the Apollo // Orbit saved setting or auto.")
    parser.add_argument("--gpu-index", type=int, default=None,
                        help="Primary GPU index (e.g. 0 or 1); two-GPU mode adds another available GPU.")
    parser.add_argument("--resume", action="store_true")
    return parser




def main():
    args = build_parser().parse_args()
    try:
        train(args)
    except (ValueError, OSError, FloatingPointError) as exc:
        raise SystemExit(f"Training refused: {exc}") from exc


if __name__ == "__main__":
    main()
