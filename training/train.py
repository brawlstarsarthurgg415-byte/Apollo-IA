"""Train Apollo's randomly initialized decoder on explicitly separated datasets."""
import argparse
import hashlib
import json
import math
import os
import secrets
import shutil
import stat
import time
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from apollo.model import ApolloConfig, ApolloLM
from apollo.tokenizer import ByteBPETokenizer, SEQUENCE_FORMAT_RAW, SEQUENCE_FORMAT_SFT

SFT_EXAMPLE_SEPARATOR = "\n<APOLLO_SFT_EXAMPLE_BOUNDARY>\n"


def split_sft_examples(text: str) -> list[str]:
    pieces = text.split(SFT_EXAMPLE_SEPARATOR)
    return [piece.strip() for piece in pieces if piece.strip()]
from apollo.dataset import (
    document_content_fingerprints, normalize_project_id, read_approved_manifest, risk_findings,
)
from apollo.devices import resolve_device_plan, print_device_plan
from apollo.runtime import load_config
from apollo.safe_files import open_regular_file, read_regular_file


SAFE_DATASET_FD_API = (
    hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
    and os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.listdir in os.supports_fd
)


def _stat_identity(info) -> tuple[int, int]:
    return int(info.st_dev), int(info.st_ino)


def _read_from_fd(file_fd: int, maximum_bytes: int) -> bytes:
    chunks = []
    remaining = maximum_bytes + 1
    while remaining:
        chunk = os.read(file_fd, min(1024 * 1024, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def load_texts(folder: str | Path) -> list[tuple[str, str, str]]:
    """Read UTF-8 files through pinned directory FDs and no-follow opens.

    O_NOFOLLOW is enforced by the kernel at open time, not only checked earlier.
    fstat() is compared to the no-follow directory entry to detect replacement.
    """
    root = Path(folder).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Dataset directory not found: {root}")

    if not SAFE_DATASET_FD_API:
        raise RuntimeError(
            "Safe dataset access requires O_NOFOLLOW, O_DIRECTORY and dir_fd support; "
            "this runtime does not provide the required primitives, so dataset loading is refused. "
            "Termux support depends on the Python/Android build and must be tested on-device."
        )

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    root_fd = os.open(str(root), directory_flags)
    items: list[tuple[str, str, str]] = []

    def visit(directory_fd: int, prefix: str = "") -> None:
        for name in sorted(os.listdir(directory_fd)):
            relative = f"{prefix}/{name}" if prefix else name
            try:
                entry = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            except OSError as exc:
                raise ValueError(
                    f"Dataset entry changed during safe inspection ({relative}); refusing to read it."
                ) from exc

            if stat.S_ISLNK(entry.st_mode):
                raise ValueError(
                    f"Dataset contains a symbolic-link directory or file ({relative}); refusing to follow it."
                )

            if stat.S_ISDIR(entry.st_mode):
                child_fd = None
                try:
                    child_fd = os.open(name, directory_flags, dir_fd=directory_fd)
                    opened = os.fstat(child_fd)
                    if not stat.S_ISDIR(opened.st_mode) or _stat_identity(opened) != _stat_identity(entry):
                        raise ValueError(
                            f"Dataset directory changed between inspection and open ({relative}); refusing to read it."
                        )
                    visit(child_fd, relative)
                except OSError as exc:
                    raise ValueError(
                        f"Dataset directory changed during safe open ({relative}); refusing to read it."
                    ) from exc
                finally:
                    if child_fd is not None:
                        os.close(child_fd)
                continue

            if not name.lower().endswith(".txt"):
                continue
            if not stat.S_ISREG(entry.st_mode):
                raise ValueError(f"Dataset text entry is not a regular file ({relative}); refusing to read it.")

            file_fd = None
            try:
                file_fd = os.open(name, file_flags, dir_fd=directory_fd)
                opened = os.fstat(file_fd)
                if not stat.S_ISREG(opened.st_mode) or _stat_identity(opened) != _stat_identity(entry):
                    raise ValueError(
                        f"Dataset file changed between inspection and open ({relative}); refusing to read it."
                    )
                if opened.st_size > 20_000_000:
                    raise ValueError(f"Dataset file exceeds 20 MB limit: {relative}")
                raw = _read_from_fd(file_fd, 20_000_000)
                after = os.fstat(file_fd)
                if len(raw) > 20_000_000:
                    raise ValueError(f"Dataset file exceeds 20 MB limit: {relative}")
                if (opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns) != (
                    after.st_size, after.st_mtime_ns, after.st_ctime_ns
                ):
                    raise ValueError(
                        f"Dataset file changed while being read ({relative}); refusing inconsistent content."
                    )
                text = raw.decode("utf-8", errors="strict")
                if text.strip():
                    items.append((relative, text, hashlib.sha256(raw).hexdigest()))
            except OSError as exc:
                raise ValueError(
                    f"Dataset file changed during safe open ({relative}); refusing to read it."
                ) from exc
            finally:
                if file_fd is not None:
                    os.close(file_fd)

    try:
        visit(root_fd)
    finally:
        os.close(root_fd)

    if not items:
        raise ValueError(f"No non-empty UTF-8 .txt files found in {root}")
    return items

def _manifest_sources(folder: Path, documents: list[tuple[str, str, str]]) -> set[str]:
    manifest = folder / "manifest.jsonl"
    try:
        records = read_approved_manifest(manifest, folder.name)
    except ValueError as exc:
        raise ValueError(f"Invalid provenance manifest {manifest}: {exc}") from exc
    if not records:
        raise ValueError(f"Provenance manifest is missing or empty: {manifest}")
    expected = {name: raw_sha256 for name, _text, raw_sha256 in documents}
    ids: set[str] = set()
    seen_files: set[str] = set()
    for row in records:
        filename = row["file"]
        if filename not in expected:
            raise ValueError(f"Manifest file path is invalid or absent from split: {filename}")
        if filename in seen_files:
            raise ValueError(f"Duplicate manifest entry for file: {filename}")
        if row["sha256"] != expected[filename]:
            raise ValueError(f"Manifest SHA-256 mismatch for original file bytes: {filename}")
        seen_files.add(filename)
        ids.add(f"source_id:{row['source_id']}")
        ids.add(f"project:{normalize_project_id(row['project'])}")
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
    """Flag exact or high-overlap text reuse of all independent held-out task prompts."""
    evaluation_root = Path(__file__).resolve().parent / "evaluation"
    task_paths = (
        evaluation_root / "code_tasks.jsonl",
        evaluation_root / "fundamentals_tasks.jsonl",
        evaluation_root / "studio_tasks.jsonl",
    )
    tasks = []
    for task_path in task_paths:
        if not task_path.is_file():
            continue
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

    for split_name, split_docs in (("training", train_docs), ("validation", val_docs)):
        for filename, text, _raw_sha in split_docs:
            findings = risk_findings(text)
            if findings:
                raise ValueError(
                    f"Potential secret/personal-data markers in {split_name} dataset file {filename}: "
                    f"{', '.join(findings)}. Matched values are not displayed. "
                    "The detector is heuristic; human review remains mandatory."
                )

    train_content_hashes: set[str] = set()
    for _name, text, raw_sha256 in train_docs:
        train_content_hashes.update(document_content_fingerprints(raw_sha256, text))
    repeated = [
        name for name, text, raw_sha256 in val_docs
        if document_content_fingerprints(raw_sha256, text) & train_content_hashes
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


def encode_documents(
    tok: ByteBPETokenizer,
    documents,
    context: int,
    label: str,
    sft_format: bool = False,
) -> list[list[int]]:
    """Encode each independent example with optional BOS/EOS sequence boundaries."""
    encoded = []
    too_short = []
    for name, text, _raw_sha in documents:
        segments = split_sft_examples(text) if sft_format else [text]
        ids = []
        for segment in segments:
            ids.extend(tok.encode(segment, add_special_tokens=sft_format))
        if len(ids) < (3 if sft_format else context + 1):
            too_short.append((name, len(ids)))
        else:
            encoded.append(ids)
    if too_short:
        detail = ", ".join(f"{name}={count}" for name, count in too_short[:12])
        requirement = "3 tokens including BOS/EOS" if sft_format else f"{context + 1} tokens"
        raise ValueError(f"{label} contains documents shorter than {requirement}: {detail}")
    if not encoded:
        raise ValueError(f"{label} split is empty after tokenization.")
    return encoded


def encode_sft_documents(tok, documents, label: str) -> list[tuple[list[int], int]]:
    """Encode prompt/answer pairs and return the first answer-token index for loss masking."""
    encoded = []
    for name, text, _raw_sha in documents:
        for segment in split_sft_examples(text):
            if "\nSaída completa:\n" not in segment:
                raise ValueError(f"{label} example {name} is missing the exact answer marker.")
            prompt, answer = segment.split("\nSaída completa:\n", 1)
            if "\nPedido do usuário:\n" not in prompt or not prompt.split("\nPedido do usuário:\n", 1)[1].strip():
                raise ValueError(f"{label} example {name} is missing the Studio user-request section.")
            answer = answer.strip()
            if not answer:
                raise ValueError(f"{label} example {name} has an empty answer.")
            prompt_ids = tok.encode(prompt + "\nSaída completa:\n", add_special_tokens=False)
            answer_ids = tok.encode(answer, add_special_tokens=False)
            ids = [1] + prompt_ids + answer_ids + [2]
            answer_start = 1 + len(prompt_ids)
            if answer_start >= len(ids) - 1:
                raise ValueError(f"{label} example {name} has no answer tokens.")
            encoded.append((ids, answer_start))
    if not encoded:
        raise ValueError(f"{label} split is empty after SFT encoding.")
    return encoded


def batch_sft(examples: list[tuple[list[int], int]], size: int, ctx: int, device: torch.device):
    """Sample prompt-conditioned answer windows; prompt tokens are context, never loss targets."""
    usable = [item for item in examples if len(item[0]) >= 2 and 1 <= item[1] < len(item[0])]
    if not usable:
        raise ValueError("No SFT example contains a non-empty answer.")
    if size <= len(usable):
        indexes = torch.randperm(len(usable))[:size].tolist()
    else:
        indexes = torch.randint(0, len(usable), (size,)).tolist()
    x_rows, y_rows = [], []
    for doc_index in indexes:
        doc, answer_start = usable[doc_index]
        span = min(ctx, len(doc) - 1)
        max_start = max(0, len(doc) - span - 1)
        min_start = max(0, answer_start - span)
        start = int(torch.randint(min_start, max_start + 1, (1,)).item()) if max_start > min_start else min_start
        chunk = doc[start:start + span + 1]
        x_rows.append(chunk[:-1])
        targets = chunk[1:]
        y_rows.append([
            token if start + offset + 1 >= answer_start else -100
            for offset, token in enumerate(targets)
        ])
    padded_length = max(len(row) for row in x_rows)
    x = torch.zeros((size, padded_length), dtype=torch.long, device=device)
    y = torch.full((size, padded_length), -100, dtype=torch.long, device=device)
    for index, (x_row, y_row) in enumerate(zip(x_rows, y_rows)):
        x[index, :len(x_row)] = torch.tensor(x_row, dtype=torch.long, device=device)
        y[index, :len(y_row)] = torch.tensor(y_row, dtype=torch.long, device=device)
    if not bool((y != -100).any().item()):
        raise ValueError("SFT batch contains no answer-token targets.")
    return x, y


def evaluate_sft_token_loss(
    model: torch.nn.Module,
    examples: list[tuple[list[int], int]],
    context: int,
    device: torch.device,
    vocab_size: int,
) -> tuple[float, int]:
    """Evaluate every answer token and EOS deterministically; prompt labels are excluded."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    target_chunk = max(1, context // 2)
    try:
        with torch.no_grad():
            for document, answer_start in examples:
                next_target = answer_start
                while next_target < len(document):
                    target_end = min(len(document) - 1, next_target + target_chunk - 1)
                    target_count = target_end - next_target + 1
                    input_start = max(0, next_target - (context - target_count + 1))
                    chunk = document[input_start:target_end + 1]
                    if len(chunk) < 2:
                        raise ValueError("SFT validation window has insufficient causal context.")
                    values = torch.tensor(chunk, dtype=torch.long, device=device).unsqueeze(0)
                    logits = model(values[:, :-1])
                    labels = values[:, 1:]
                    global_positions = torch.arange(input_start + 1, target_end + 1, dtype=torch.long, device=device)
                    mask = global_positions >= next_target
                    selected_logits = logits[:, mask, :]
                    selected_labels = labels[:, mask]
                    loss = F.cross_entropy(
                        selected_logits.reshape(-1, vocab_size),
                        selected_labels.reshape(-1),
                        reduction="sum",
                    )
                    _require_finite_tensor(loss, "full SFT answer validation loss")
                    total_loss += float(loss.item())
                    total_tokens += int(selected_labels.numel())
                    next_target = target_end + 1
    finally:
        model.train(was_training)
    if total_tokens == 0:
        raise ValueError("Independent SFT validation split has no answer tokens.")
    return total_loss / total_tokens, total_tokens


def batch(documents: list[list[int]], size: int, ctx: int, device: torch.device):
    """Sample variable-length chunks and right-pad ignored labels, preserving every short example."""
    usable = [doc for doc in documents if len(doc) >= 2]
    if not usable:
        raise ValueError("No training document contains at least two tokens.")
    if size <= len(usable):
        indexes = torch.randperm(len(usable))[:size].tolist()
    else:
        indexes = torch.randint(0, len(usable), (size,)).tolist()
    x_rows = []
    y_rows = []
    for doc_index in indexes:
        doc = usable[doc_index]
        span = min(ctx, len(doc) - 1)
        max_start = max(0, len(doc) - span - 1)
        start = int(torch.randint(0, max_start + 1, (1,)).item()) if max_start else 0
        chunk = doc[start:start + span + 1]
        x_rows.append(chunk[:-1])
        y_rows.append(chunk[1:])
    padded_length = max(len(row) for row in x_rows)
    x = torch.zeros((size, padded_length), dtype=torch.long, device=device)
    y = torch.full((size, padded_length), -100, dtype=torch.long, device=device)
    for index, (x_row, y_row) in enumerate(zip(x_rows, y_rows)):
        x[index, :len(x_row)] = torch.tensor(x_row, dtype=torch.long, device=device)
        y[index, :len(y_row)] = torch.tensor(y_row, dtype=torch.long, device=device)
    return x, y


def evaluate_token_loss(
    model: torch.nn.Module,
    documents: list[list[int]],
    context: int,
    device: torch.device,
    vocab_size: int,
) -> tuple[float, int]:
    """Evaluate every token in the supplied split deterministically."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        with torch.no_grad():
            for document in documents:
                for start in range(0, len(document) - 1, context):
                    chunk = document[start:start + context + 1]
                    if len(chunk) < 2:
                        continue
                    values = torch.tensor(chunk, dtype=torch.long, device=device).unsqueeze(0)
                    logits = model(values[:, :-1])
                    labels = values[:, 1:]
                    loss = F.cross_entropy(
                        logits.reshape(-1, vocab_size),
                        labels.reshape(-1),
                        reduction="sum",
                    )
                    _require_finite_tensor(loss, "full validation loss")
                    total_loss += float(loss.item())
                    total_tokens += labels.numel()
    finally:
        model.train(was_training)
    if total_tokens == 0:
        raise ValueError("Independent validation split has no evaluable tokens.")
    return total_loss / total_tokens, total_tokens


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


def _checkpoint_learning_rate(optimizer_state: dict) -> float:
    groups = optimizer_state.get("param_groups") if isinstance(optimizer_state, dict) else None
    if not isinstance(groups, list) or not groups:
        raise ValueError("Checkpoint optimizer has no parameter groups or learning rate.")
    rates = [_validate_learning_rate(group.get("lr")) for group in groups]
    if any(not math.isclose(rate, rates[0], rel_tol=1e-12, abs_tol=0.0) for rate in rates[1:]):
        raise ValueError(
            "Checkpoint has multiple distinct optimizer learning rates; refusing ambiguous resume policy."
        )
    return rates[0]

def _estimated_checkpoint_bytes(model: ApolloLM) -> int:
    # FP32 model + two AdamW moment buffers + metadata and serialization overhead.
    params = sum(parameter.numel() for parameter in model.parameters())
    return int(params * 16 + 2 * 1024 * 1024)


def _checkpoint_entry_signature(directory_fd: int, name: str):
    """Return a no-follow identity/signature for a regular checkpoint file."""
    try:
        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode):
        raise OSError("Checkpoint destination is a symbolic link; refusing to follow or replace it.")
    if not stat.S_ISREG(info.st_mode):
        raise OSError("Checkpoint destination is not a regular file; refusing to replace it.")
    return (
        int(info.st_dev), int(info.st_ino), int(info.st_size),
        int(info.st_mtime_ns), int(info.st_ctime_ns), int(info.st_mode),
    )


def _safe_checkpoint_save(payload: dict, checkpoint_path: Path, estimated_bytes: int,
                          reserve_bytes: int) -> int:
    """Create an exclusive same-directory temporary file and refuse changed destinations."""
    _validate_checkpoint_payload(payload)
    checkpoint_path = Path(checkpoint_path).expanduser()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    parent = checkpoint_path.parent.resolve(strict=True)
    name = checkpoint_path.name
    if not name or name in {".", ".."}:
        raise OSError("Invalid checkpoint destination name.")

    required_flags = (
        hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and os.rename in os.supports_dir_fd
    )
    if not required_flags:
        raise OSError(
            "Safe checkpoint replacement requires O_NOFOLLOW, O_DIRECTORY and dir_fd support; "
            "this runtime does not provide the required primitives."
        )

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    directory_fd = os.open(str(parent), directory_flags)
    temporary_name = None
    temporary_identity = None
    descriptor = None
    try:
        directory_info = os.fstat(directory_fd)
        if not stat.S_ISDIR(directory_info.st_mode):
            raise OSError("Checkpoint parent is not a real directory.")
        previous_signature = _checkpoint_entry_signature(directory_fd, name)
        old_bytes = previous_signature[2] if previous_signature else 0
        free = shutil.disk_usage(parent).free
        required = estimated_bytes + old_bytes + reserve_bytes
        if free < required:
            raise OSError(
                f"Insufficient disk space for safe checkpoint: free={free} bytes, "
                f"required≈{required} bytes (new estimate + old checkpoint + reserve). "
                "The previous checkpoint was not changed."
            )

        temporary_flags = (
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            | getattr(os, "O_CLOEXEC", 0)
        )
        for _attempt in range(8):
            candidate = f".{name}.apollo-{secrets.token_hex(16)}.tmp"
            try:
                descriptor = os.open(candidate, temporary_flags, 0o600, dir_fd=directory_fd)
                temporary_name = candidate
                break
            except FileExistsError:
                continue
        if descriptor is None or temporary_name is None:
            raise OSError("Could not allocate a unique exclusive checkpoint temporary file.")

        opened_temp = os.fstat(descriptor)
        temporary_identity = _stat_identity(opened_temp)
        if not stat.S_ISREG(opened_temp.st_mode) or opened_temp.st_nlink != 1:
            raise OSError("Checkpoint temporary entry is not a private regular file.")

        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
            written = os.fstat(handle.fileno())
            actual = written.st_size
            free_after_write = shutil.disk_usage(parent).free
            if actual > estimated_bytes or free_after_write < old_bytes + reserve_bytes:
                raise OSError(
                    f"Checkpoint safety check failed after serialization (actual={actual}, "
                    f"estimate={estimated_bytes}, free={free_after_write}); old checkpoint preserved."
                )

            temporary_entry = os.stat(
                temporary_name, dir_fd=directory_fd, follow_symlinks=False
            )
            if (not stat.S_ISREG(temporary_entry.st_mode)
                    or _stat_identity(temporary_entry) != _stat_identity(written)
                    or temporary_entry.st_nlink != 1):
                raise OSError(
                    "Checkpoint temporary path changed during serialization; refusing to publish it."
                )

            current_signature = _checkpoint_entry_signature(directory_fd, name)
            if current_signature != previous_signature:
                raise OSError(
                    "Checkpoint destination changed during serialization; refusing to overwrite the unexpected destination."
                )

            os.rename(
                temporary_name, name,
                src_dir_fd=directory_fd, dst_dir_fd=directory_fd,
            )
            temporary_name = None
            try:
                os.fsync(directory_fd)
            except OSError:
                pass
            return actual
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if temporary_name is not None:
            try:
                leftover = os.stat(
                    temporary_name, dir_fd=directory_fd, follow_symlinks=False
                )
                if temporary_identity is None or _stat_identity(leftover) == temporary_identity:
                    os.unlink(temporary_name, dir_fd=directory_fd)
            except FileNotFoundError:
                pass
        os.close(directory_fd)

def train(args) -> dict:
    if min(args.steps, args.batch_size, args.context, args.width, args.layers, args.heads,
           args.checkpoint_every, args.log_every) < 1:
        raise ValueError("steps, batch-size, context, width, layers, heads, checkpoint-every and log-every must be positive.")
    args.lr = _validate_learning_rate(args.lr)
    dropout = float(getattr(args, "dropout", 0.1))
    if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be finite and in [0, 1).")
    weight_decay = float(getattr(args, "weight_decay", 0.01))
    if not math.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError("weight_decay must be finite and non-negative.")
    patience_steps = int(getattr(args, "patience_steps", 0))
    min_delta = float(getattr(args, "min_delta", 0.0))
    if patience_steps < 0 or not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("patience_steps and min_delta must be finite and non-negative.")
    sft_format = bool(getattr(args, "sft_format", False))
    sequence_format = SEQUENCE_FORMAT_SFT if sft_format else SEQUENCE_FORMAT_RAW
    selection_metric = (
        "full_deterministic_answer_only_validation_loss"
        if sft_format else "full_deterministic_token_weighted_validation_loss"
    )
    resume_lr_policy = getattr(args, "resume_lr_policy", "checkpoint")
    if resume_lr_policy not in {"checkpoint", "requested"}:
        raise ValueError("resume-lr-policy must be 'checkpoint' or 'requested'.")
    resume_data_policy = getattr(args, "resume_data_policy", "strict")
    if resume_data_policy not in {"strict", "update"}:
        raise ValueError("resume-data-policy must be 'strict' or 'update'.")
    requested_learning_rate = args.lr
    checkpoint_learning_rate = None
    effective_learning_rate = requested_learning_rate
    learning_rate_mismatch = False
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
    best_checkpoint_path = out / "best_checkpoint.pt"

    checkpoint_provenance = {"initialization": "random_from_scratch", "pretrained_weights": False, "external_inference_api": False}
    dataset_changed_on_resume = False
    data_revision_history = []
    if args.resume:
        try:
            with open_regular_file(checkpoint_path) as checkpoint_handle:
                state = torch.load(checkpoint_handle, map_location=device, weights_only=True)
        except FileNotFoundError as exc:
            raise ValueError("--resume was specified, but checkpoint.pt does not exist.") from exc
        tok = ByteBPETokenizer.load(tokenizer_path)
        declared_provenance = state.get("provenance")
        if isinstance(declared_provenance, dict):
            checkpoint_provenance = {
                "initialization": declared_provenance.get("initialization", "unknown"),
                "pretrained_weights": declared_provenance.get("pretrained_weights"),
                "external_inference_api": declared_provenance.get("external_inference_api"),
            }
        else:
            checkpoint_provenance = {"initialization": "unverified_legacy_checkpoint", "pretrained_weights": None, "external_inference_api": None}
        previous_train_fp = state.get("train_fingerprint")
        previous_val_fp = state.get("validation_fingerprint")
        if not isinstance(previous_train_fp, str) or not isinstance(previous_val_fp, str):
            raise ValueError("Checkpoint is missing dataset fingerprints; refusing resume.")
        dataset_changed_on_resume = previous_train_fp != train_fp or previous_val_fp != val_fp
        prior_history = state.get("data_revision_history", [])
        if not isinstance(prior_history, list) or not all(isinstance(item, dict) for item in prior_history):
            raise ValueError("Checkpoint has an invalid dataset revision history; refusing resume.")
        data_revision_history = list(prior_history)
        if dataset_changed_on_resume and resume_data_policy == "update":
            previous_output = state.get("training_output_directory")
            if isinstance(previous_output, str) and Path(previous_output).expanduser().resolve() == out.resolve():
                raise ValueError(
                    "Dataset revision update must use a new --out directory to preserve the previous checkpoint for rollback."
                )
        if dataset_changed_on_resume and resume_data_policy == "strict":
            raise ValueError(
                "Dataset changed since checkpoint; strict resume refused. "
                "Only after reviewing and approving the new dataset, use "
                "--resume-data-policy update with a new --out directory containing copies "
                "of the previous checkpoint.pt and tokenizer.json. The default remains strict."
            )
        if dataset_changed_on_resume:
            data_revision_history.append({
                "previous_train_fingerprint": previous_train_fp,
                "previous_validation_fingerprint": previous_val_fp,
                "train_fingerprint": train_fp,
                "validation_fingerprint": val_fp,
                "policy": "explicit_update",
                "step_before_update": int(state.get("step", 0)),
            })
        config = ApolloConfig(**state["config"])
        checkpoint_sequence_format = state.get("sequence_format", SEQUENCE_FORMAT_RAW)
        if checkpoint_sequence_format != sequence_format:
            raise ValueError(f"Checkpoint sequence_format={checkpoint_sequence_format} differs from requested {sequence_format}.")
        requested = {"context": args.context, "width": args.width, "layers": args.layers, "heads": args.heads, "dropout": dropout}
        for name, value in requested.items():
            if getattr(config, name) != value:
                raise ValueError(f"Checkpoint {name}={getattr(config, name)} differs from requested {value}.")
    else:
        if checkpoint_path.exists():
            raise ValueError(f"Checkpoint already exists at {checkpoint_path}; use --resume or choose another --out.")
        tokenizer_texts = [segment for _, text, _ in train_docs for segment in (split_sft_examples(text) if sft_format else [text])]
        tok = ByteBPETokenizer.train(tokenizer_texts, args.vocab_size)
        config = ApolloConfig(tok.vocab_size, args.context, args.width, args.layers, args.heads, dropout)
        state = None

    if sft_format:
        train_ids = encode_sft_documents(tok, train_docs, "Training")
        val_ids = encode_sft_documents(tok, val_docs, "Validation")
    else:
        train_ids = encode_documents(tok, train_docs, args.context, "Training")
        val_ids = encode_documents(tok, val_docs, args.context, "Validation")
    tok.save(tokenizer_path)
    base_model = ApolloLM(config).to(device)
    forward_model = (torch.nn.DataParallel(base_model, device_ids=plan.device_ids)
                     if plan.data_parallel else base_model)
    optimizer = torch.optim.AdamW(
        base_model.parameters(),
        lr=requested_learning_rate,
        weight_decay=weight_decay,
    )
    start_step = 0
    history = []
    optimizer_resumed = False
    best_validation_loss = float("inf")
    best_step = 0
    if args.resume and best_checkpoint_path.is_file():
        with open_regular_file(best_checkpoint_path) as best_handle:
            best_state = torch.load(best_handle, map_location="cpu", weights_only=True)
        if (best_state.get("train_fingerprint") != train_fp
                or best_state.get("validation_fingerprint") != val_fp):
            raise ValueError("Best checkpoint dataset fingerprints do not match the current splits.")
        candidate_loss = best_state.get("best_validation_loss")
        candidate_step = best_state.get("best_step", best_state.get("step"))
        if isinstance(candidate_loss, (int, float)) and math.isfinite(float(candidate_loss)):
            best_validation_loss = float(candidate_loss)
            best_step = int(candidate_step)
    if state is not None:
        base_model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        checkpoint_learning_rate = _checkpoint_learning_rate(optimizer.state_dict())
        learning_rate_mismatch = not math.isclose(
            requested_learning_rate, checkpoint_learning_rate, rel_tol=1e-12, abs_tol=0.0
        )
        effective_learning_rate = (
            checkpoint_learning_rate if resume_lr_policy == "checkpoint"
            else requested_learning_rate
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = effective_learning_rate
        if learning_rate_mismatch:
            print(
                "Learning-rate mismatch on resume: "
                f"requested={requested_learning_rate:.12g}, "
                f"checkpoint={checkpoint_learning_rate:.12g}, "
                f"policy={resume_lr_policy}, effective={effective_learning_rate:.12g}",
                flush=True,
            )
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
    max_step = start_step + args.steps
    early_stopped = False
    stop_reason = "maximum_steps_reached"
    last_train_loss = None
    last_full_train_loss = None
    last_train_tokens = 0
    last_validation_loss = None
    last_validation_tokens = 0
    actual_step = start_step

    for step in range(start_step + 1, max_step + 1):
        actual_step = step
        optimizer.zero_grad(set_to_none=True)
        x, y = (
            batch_sft(train_ids, args.batch_size, args.context, device)
            if sft_format else batch(train_ids, args.batch_size, args.context, device)
        )
        logits = forward_model(x)
        loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), y.reshape(-1), ignore_index=-100)
        _require_finite_tensor(loss, "training loss")
        loss.backward()
        _assert_finite_gradients(base_model)
        gradient_norm = torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        _require_finite_tensor(gradient_norm, "gradient norm after clipping")
        _assert_finite_gradients(base_model)
        optimizer.step()
        _assert_finite_weights(base_model)
        last_train_loss = float(loss.item())

        validation_due = step == start_step + 1 or step % args.log_every == 0 or step == max_step
        improved = False
        if validation_due:
            train_loss, train_tokens = (
                evaluate_sft_token_loss(base_model, train_ids, args.context, device, config.vocab_size)
                if sft_format else
                evaluate_token_loss(base_model, train_ids, args.context, device, config.vocab_size)
            )
            last_full_train_loss = train_loss
            last_train_tokens = train_tokens
            validation_loss, validation_tokens = (
                evaluate_sft_token_loss(base_model, val_ids, args.context, device, config.vocab_size)
                if sft_format else
                evaluate_token_loss(base_model, val_ids, args.context, device, config.vocab_size)
            )
            last_validation_loss = validation_loss
            last_validation_tokens = validation_tokens
            improved = (
                not math.isfinite(best_validation_loss)
                or validation_loss < best_validation_loss - min_delta
            )
            if improved:
                best_validation_loss = validation_loss
                best_step = step
            record = {
                "step": step,
                "train_loss": train_loss,
                "train_tokens": train_tokens,
                "last_batch_train_loss": last_train_loss,
                "validation_loss": validation_loss,
                "validation_tokens": validation_tokens,
                "best_validation_loss": best_validation_loss,
                "best_step": best_step,
                "new_best": improved,
            }
            history.append(record)
            print(json.dumps(record), flush=True)

        save_latest = step % args.checkpoint_every == 0 or step == max_step
        if save_latest or improved:
            _assert_finite_gradients(base_model)
            _assert_finite_weights(base_model)
            payload = {
                "step": step,
                "config": config.to_dict(),
                "sequence_format": sequence_format,
                "model": base_model.state_dict(),
                "provenance": dict(checkpoint_provenance),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "train_fingerprint": train_fp,
                "validation_fingerprint": val_fp,
                "data_revision_history": data_revision_history,
                "training_output_directory": str(out.resolve()),
                "gpu_mode": plan.requested_mode,
                "gpu_index_requested": args.gpu_index,
                "gpu_primary_index": plan.device_ids[0] if plan.device_ids else None,
                "gpu_backend": plan.backend,
                "gpu_detected": plan.detected,
                "gpu_used": plan.used,
                "optimizer_state_restored_on_resume": optimizer_resumed,
                "learning_rate": {
                    "requested": requested_learning_rate,
                    "checkpoint": checkpoint_learning_rate,
                    "effective": effective_learning_rate,
                    "resume_policy": resume_lr_policy,
                    "mismatch": learning_rate_mismatch,
                },
                "weight_decay": weight_decay,
                "selection_metric": selection_metric,
                "best_validation_loss": best_validation_loss,
                "best_step": best_step,
                "patience_steps": patience_steps,
                "min_delta": min_delta,
            }
            if save_latest:
                saved_bytes = _safe_checkpoint_save(
                    payload, checkpoint_path, estimated_bytes, reserve_bytes
                )
                print(f"Latest checkpoint saved: step {step}, {saved_bytes} bytes", flush=True)
            if improved:
                best_bytes = _safe_checkpoint_save(
                    payload, best_checkpoint_path, estimated_bytes, reserve_bytes
                )
                print(
                    f"Best checkpoint saved: step {step}, validation={best_validation_loss:.6f}, "
                    f"{best_bytes} bytes",
                    flush=True,
                )

        if (patience_steps > 0 and best_step > 0
                and step - best_step >= patience_steps):
            early_stopped = True
            stop_reason = "validation_patience_exhausted"
            print(json.dumps({
                "event": "early_stop",
                "step": step,
                "best_step": best_step,
                "best_validation_loss": best_validation_loss,
                "patience_steps": patience_steps,
            }), flush=True)
            break

    if not best_checkpoint_path.is_file():
        raise RuntimeError("Training produced no best-validation checkpoint.")
    summary = {
        "status": "experimental_training_completed", "steps": actual_step,
        "sequence_format": sequence_format,
        "device": str(device), "gpu_mode": plan.requested_mode,
        "gpu_index_requested": args.gpu_index,
        "gpu_primary_index": plan.device_ids[0] if plan.device_ids else None,
        "gpu_backend": plan.backend,
        "gpu_detected": plan.detected, "gpu_used": plan.used,
        "multi_gpu_training": plan.data_parallel, "gpu_warning": plan.warning,
        "parameters": sum(parameter.numel() for parameter in base_model.parameters()),
        "elapsed_seconds": round(time.time() - started, 3),
        "metrics": history[-1] if history else None,
        "history": history,
        "final_train_loss": last_full_train_loss,
        "last_batch_train_loss": last_train_loss,
        "train_tokens_per_eval": last_train_tokens,
        "final_validation_loss": last_validation_loss,
        "validation_tokens_per_eval": last_validation_tokens,
        "training_loss_scope": "answer_tokens_and_eos_only" if sft_format else "all_next_tokens",
        "validation_loss_scope": "answer_tokens_and_eos_only" if sft_format else "all_next_tokens",
        "validation_source": (
            "full_deterministic_answer_only_validation"
            if sft_format else "full_deterministic_token_weighted_validation"
        ),
        "selection_metric": selection_metric,
        "best_validation_loss": best_validation_loss,
        "best_checkpoint_step": best_step,
        "best_checkpoint_path": str(best_checkpoint_path),
        "best_checkpoint_bytes": best_checkpoint_path.stat().st_size,
        "early_stopped": early_stopped,
        "stop_reason": stop_reason,
        "patience_steps": patience_steps,
        "min_delta": min_delta,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "checkpoint_provenance": dict(checkpoint_provenance),
        "initialization": checkpoint_provenance.get("initialization"),
        "pretrained_weights": checkpoint_provenance.get("pretrained_weights"),
        "external_inference_api": checkpoint_provenance.get("external_inference_api"),
        "optimizer_resumed": optimizer_resumed,
        "optimizer_state_entries": len(optimizer.state),
        "requested_learning_rate": requested_learning_rate,
        "checkpoint_learning_rate": checkpoint_learning_rate,
        "effective_learning_rate": effective_learning_rate,
        "resume_lr_policy": resume_lr_policy,
        "learning_rate_mismatch": learning_rate_mismatch,
        "resume_data_policy": resume_data_policy,
        "dataset_changed_on_resume": dataset_changed_on_resume,
        "data_revision_history": data_revision_history,
        "validation_split": "independent_directory",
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
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience-steps", type=int, default=0,
                        help="Stop after this many steps without full-validation improvement; zero disables.")
    parser.add_argument("--min-delta", type=float, default=0.0,
                        help="Minimum full-validation loss decrease required to select a new best checkpoint.")
    parser.add_argument(
        "--resume-lr-policy", choices=("checkpoint", "requested"), default="checkpoint",
        help="On resume, keep the checkpoint LR (default) or explicitly apply --lr.",
    )
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--checkpoint-reserve-mb", type=int, default=64,
                        help="Minimum free disk reserve kept after an atomic checkpoint write.")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-mode", choices=("auto", "one", "two"), default=None,
                        help="GPU selection; defaults to the Apollo // Orbit saved setting or auto.")
    parser.add_argument("--gpu-index", type=int, default=None,
                        help="Primary GPU index (e.g. 0 or 1); two-GPU mode adds another available GPU.")
    parser.add_argument(
        "--resume-data-policy", choices=("strict", "update"), default="strict",
        help=(
            "On resume, strict refuses changed dataset fingerprints (default); update explicitly "
            "accepts a newly reviewed train/validation revision while retaining the checkpoint tokenizer."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sft-format", action="store_true",
                        help="Train each task/answer example with BOS/EOS and variable-length padded batches.")
    return parser




def main():
    args = build_parser().parse_args()
    try:
        train(args)
    except (ValueError, OSError, FloatingPointError) as exc:
        raise SystemExit(f"Training refused: {exc}") from exc


if __name__ == "__main__":
    main()
