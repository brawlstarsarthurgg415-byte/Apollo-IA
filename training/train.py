"""Train Apollo's randomly initialized decoder on explicitly separated datasets."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from apollo.model import ApolloConfig, ApolloLM
from apollo.tokenizer import ByteBPETokenizer
from apollo.dataset import ALLOWED_LICENSES


def load_texts(folder: str | Path) -> list[tuple[str, str]]:
    root = Path(folder).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Dataset directory not found: {root}")
    paths = sorted(root.rglob("*.txt"))
    items: list[tuple[str, str]] = []
    for path in paths:
        if path.stat().st_size > 20_000_000:
            raise ValueError(f"Dataset file exceeds 20 MB limit: {path}")
        text = path.read_text(encoding="utf-8", errors="strict")
        if text.strip():
            items.append((path.relative_to(root).as_posix(), text))
    if not items:
        raise ValueError(f"No non-empty UTF-8 .txt files found in {root}")
    return items


def _manifest_sources(folder: Path, documents: list[tuple[str, str]]) -> set[str]:
    manifest = folder / "manifest.jsonl"
    if not manifest.is_file():
        raise ValueError(f"Required provenance manifest is missing: {manifest}")
    expected = {name: text for name, text in documents}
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
        actual_hash = hashlib.sha256(expected[filename].encode("utf-8")).hexdigest()
        if row["sha256"] != actual_hash:
            raise ValueError(f"Manifest SHA-256 mismatch for {filename}")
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


def _near_duplicate_candidates(train_docs: list[tuple[str, str]], val_docs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    indexed: dict[tuple[int, int], list[tuple[str, int]]] = {}
    for name, text in train_docs:
        signature = _simhash(text)
        if signature is None:
            continue
        for band in range(4):
            key = (band, (signature >> (band * 16)) & 0xFFFF)
            indexed.setdefault(key, []).append((name, signature))
    matches = []
    for val_name, text in val_docs:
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


def validate_split(train_dir: str | Path, validation_dir: str | Path) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    train_root = Path(train_dir).expanduser().resolve()
    val_root = Path(validation_dir).expanduser().resolve()
    if train_root == val_root or train_root in val_root.parents or val_root in train_root.parents:
        raise ValueError("Training and validation directories must be separate and must not contain one another.")
    if not val_root.exists() or not val_root.is_dir():
        raise ValueError(f"Validation dataset directory not found: {val_root}. Create an independent validation split.")
    train_docs = load_texts(train_root)
    val_docs = load_texts(val_root)

    train_hashes = {hashlib.sha256(text.encode("utf-8")).hexdigest() for _, text in train_docs}
    repeated = [
        name for name, text in val_docs
        if hashlib.sha256(text.encode("utf-8")).hexdigest() in train_hashes
    ]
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
    return train_docs, val_docs


def encode_documents(tok: ByteBPETokenizer, documents: list[tuple[str, str]], context: int, label: str) -> list[list[int]]:
    encoded = [tok.encode(text, add_special_tokens=False) for _, text in documents]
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


def fingerprint(documents: list[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for name, text in documents:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def train(args) -> dict:
    if min(args.steps, args.batch_size, args.context, args.width, args.layers, args.heads, args.checkpoint_every, args.log_every) < 1:
        raise ValueError("steps, batch-size, context, width, layers, heads, checkpoint-every and log-every must be positive.")
    if args.lr <= 0:
        raise ValueError("learning rate must be positive.")
    if args.width % args.heads:
        raise ValueError("width must be divisible by heads.")

    train_docs, val_docs = validate_split(args.data, args.validation_data)
    train_fp = fingerprint(train_docs)
    val_fp = fingerprint(val_docs)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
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
        tok = ByteBPETokenizer.train([text for _, text in train_docs], args.vocab_size)
        config = ApolloConfig(tok.vocab_size, args.context, args.width, args.layers, args.heads)
        state = None

    train_ids = encode_documents(tok, train_docs, args.context, "Training")
    val_ids = encode_documents(tok, val_docs, args.context, "Validation")
    tok.save(tokenizer_path)
    model = ApolloLM(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start_step = 0
    history = []
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        history = list(state.get("history", []))
        torch.set_rng_state(state["rng"].cpu())
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    started = time.time()
    model.train()
    for step in range(start_step + 1, start_step + args.steps + 1):
        x, y = batch(train_ids, args.batch_size, args.context, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.log_every == 0:
            model.eval()
            with torch.no_grad():
                vx, vy = batch(val_ids, min(args.batch_size, 4), args.context, device)
                val_loss = float(F.cross_entropy(model(vx).reshape(-1, config.vocab_size), vy.reshape(-1)).item())
            model.train()
            record = {"step": step, "train_loss": float(loss.item()), "validation_loss": val_loss}
            history.append(record)
            print(json.dumps(record), flush=True)

        if step % args.checkpoint_every == 0 or step == start_step + args.steps:
            payload = {
                "step": step, "config": config.to_dict(), "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "history": history,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "train_fingerprint": train_fp, "validation_fingerprint": val_fp,
            }
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(payload, temporary)
            temporary.replace(checkpoint_path)
            print(f"Checkpoint saved: {checkpoint_path} (step {step})", flush=True)

    summary = {
        "status": "experimental_training_completed", "steps": start_step + args.steps,
        "device": str(device), "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "elapsed_seconds": round(time.time() - started, 3),
        "metrics": history[-1] if history else None, "initialization": "random",
        "pretrained_weights": False, "validation_source": "independent_directory",
        "train_documents": len(train_docs), "validation_documents": len(val_docs),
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
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    try:
        train(args)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Training refused: {exc}") from exc


if __name__ == "__main__":
    main()
