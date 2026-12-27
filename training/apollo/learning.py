"""Explicit local memory and manually curated training examples.

Memory is prompt context only. Training examples stay pending until reviewed,
approved, and explicitly exported to a selected train/validation split.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import time
import uuid
from pathlib import Path

from apollo.dataset import ALLOWED_LICENSES, read_approved_manifest, risk_findings, validate_manifest_record
from apollo.runtime import state_dir
from apollo.safe_files import (
    SAFE_FILE_API, _open_directory_chain, exclusive_file_lock, read_regular_file, unlink_regular_file,
    write_new_regular_file, write_regular_file,
)


def _private_directory(path: Path) -> None:
    path = Path(path).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    if not SAFE_FILE_API:
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise PermissionError(f"Private state path is not an owned real directory: {path}")
        # Keep the CLI constructible on limited platforms; actual store I/O still
        # fails closed in safe_files until descriptor-relative APIs are available.
        return
    descriptor = _open_directory_chain(path)
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISDIR(info.st_mode):
            raise OSError(f"Private state path is not a directory: {path}")
        if info.st_uid != os.getuid():
            raise PermissionError(f"Private state directory is not owned by the current user: {path}")
        os.fchmod(descriptor, 0o700)
    finally:
        os.close(descriptor)


def _read_state(path: Path, collection: str) -> dict:
    try:
        raw = read_regular_file(path, 8 * 1024 * 1024)
    except FileNotFoundError:
        return {"version": 1, collection: []}
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Local {collection} store is corrupt; refusing to overwrite it.") from exc
    if not isinstance(value, dict) or value.get("version") != 1 or not isinstance(value.get(collection), list):
        raise ValueError(f"Local {collection} store has an invalid format; refusing to overwrite it.")
    if not all(isinstance(item, dict) for item in value[collection]):
        raise ValueError(f"Local {collection} store contains a non-object record; refusing to overwrite it.")
    return value


def _save_state(path: Path, value: dict) -> None:
    write_regular_file(
        path,
        json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8"),
        maximum_bytes=8 * 1024 * 1024,
    )


class LocalMemoryStore:
    """Small, private retrieval memory. It never writes chat turns or trains weights."""

    def __init__(self, home: Path | None = None):
        self.home = Path(home) if home is not None else state_dir()
        _private_directory(self.home)
        self.path = self.home / "memory.json"
        self.lock = self.home / ".memory.lock"

    def add(self, text: str) -> dict:
        clean = str(text).strip()
        if not clean:
            raise ValueError("Memory text cannot be empty.")
        if len(clean) > 2000:
            raise ValueError("Memory text cannot exceed 2,000 characters.")
        findings = risk_findings(clean)
        if findings:
            raise ValueError(
                "Memory refused: possible personal data or secret markers (" + ", ".join(findings) + ")."
            )
        with exclusive_file_lock(self.lock):
            state = _read_state(self.path, "items")
            if any(item.get("text", "").casefold() == clean.casefold() for item in state["items"]):
                raise ValueError("That memory is already saved.")
            if len(state["items"]) >= 100:
                raise ValueError("Memory is full (100 items); delete an item before adding another.")
            item = {
                "id": uuid.uuid4().hex[:10],
                "text": clean,
                "created_at": time.time(),
            }
            state["items"].append(item)
            _save_state(self.path, state)
            return dict(item)

    def list(self) -> list[dict]:
        state = _read_state(self.path, "items")
        return [dict(item) for item in state["items"]]

    def search(self, query: str, limit: int = 3) -> list[dict]:
        terms = {word for word in re.findall(r"[\w-]+", str(query).casefold()) if len(word) > 1}
        if not terms:
            return []
        ranked = []
        for item in self.list():
            words = set(re.findall(r"[\w-]+", str(item.get("text", "")).casefold()))
            score = len(terms & words)
            if score:
                ranked.append((score, float(item.get("created_at", 0)), item))
        ranked.sort(key=lambda value: (-value[0], -value[1], value[2].get("id", "")))
        return [dict(item) for _score, _created, item in ranked[:max(1, min(10, int(limit)))]]

    def delete(self, item_id: str) -> bool:
        with exclusive_file_lock(self.lock):
            state = _read_state(self.path, "items")
            original = len(state["items"])
            state["items"] = [item for item in state["items"] if item.get("id") != item_id]
            if len(state["items"]) == original:
                return False
            _save_state(self.path, state)
            return True


PROJECT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")

def _normalise_project_id(value: str) -> str:
    project_id = str(value or "").strip()
    if not PROJECT_ID_PATTERN.fullmatch(project_id):
        raise ValueError("A stable project ID is required (1-128 characters: letters, numbers, dot, underscore, colon, slash or hyphen).")
    return project_id.casefold()


def _manifest_project_for_item(item: dict) -> str:
    project_id = item.get("project_id")
    if isinstance(project_id, str) and project_id.strip():
        return "user-teaching:" + _normalise_project_id(project_id)
    # Keep deletion/recovery compatible with exports created before project IDs were required.
    return "user-teaching-" + str(item.get("id", ""))


class TrainingExampleStore:
    """Human-curated teaching examples kept separate from conversation and memory."""

    def __init__(self, home: Path | None = None):
        self.home = Path(home) if home is not None else state_dir()
        _private_directory(self.home)
        self.path = self.home / "learning-examples.json"
        self.lock = self.home / ".learning-examples.lock"

    def add(self, text: str, *, source: str, author: str, license_name: str, project_id: str) -> dict:
        clean = str(text).strip()
        source_text = str(source).strip()
        author_text = str(author).strip()
        license_text = str(license_name).strip()
        stable_project_id = _normalise_project_id(project_id)
        if not clean:
            raise ValueError("Example text cannot be empty.")
        if len(clean) > 20000:
            raise ValueError("Example text cannot exceed 20,000 characters.")
        if not source_text or not author_text:
            raise ValueError("Source/origin and attribution/author are required.")
        if license_text not in ALLOWED_LICENSES:
            raise ValueError("License is not in the Apollo allowlist; do not guess or invent a license.")
        findings = risk_findings("\n".join((clean, source_text, author_text)))
        if findings:
            raise ValueError(
                "Example refused: possible personal data or secret markers (" + ", ".join(findings) + ")."
            )
        with exclusive_file_lock(self.lock):
            state = _read_state(self.path, "examples")
            if len(state["examples"]) >= 500:
                raise ValueError("Curated example queue is full (500 items).")
            item = {
                "id": uuid.uuid4().hex[:10],
                "text": clean,
                "source": source_text,
                "author": author_text,
                "license": license_text,
                "project_id": stable_project_id,
                "status": "pending_review",
                "created_at": time.time(),
                "updated_at": time.time(),
            }
            state["examples"].append(item)
            _save_state(self.path, state)
            return dict(item)

    def list(self) -> list[dict]:
        state = _read_state(self.path, "examples")
        return [dict(item) for item in state["examples"]]

    def get(self, example_id: str) -> dict:
        for item in self.list():
            if item.get("id") == example_id:
                return item
        raise KeyError("Training example not found.")

    def revise(self, example_id: str, text: str) -> dict:
        clean = str(text).strip()
        if not clean or len(clean) > 20000:
            raise ValueError("Revised example must contain 1 to 20,000 characters.")
        findings = risk_findings(clean)
        if findings:
            raise ValueError("Revised example refused: possible personal data or secret markers (" + ", ".join(findings) + ").")
        with exclusive_file_lock(self.lock):
            state = _read_state(self.path, "examples")
            item = next((row for row in state["examples"] if row.get("id") == example_id), None)
            if item is None:
                raise KeyError("Training example not found.")
            if item.get("status") != "pending_review":
                raise ValueError("Only pending examples can be revised; delete and resubmit an approved example.")
            item["text"] = clean
            item["updated_at"] = time.time()
            item["revisions"] = int(item.get("revisions", 0)) + 1
            _save_state(self.path, state)
            return dict(item)

    def approve(self, example_id: str) -> dict:
        with exclusive_file_lock(self.lock):
            state = _read_state(self.path, "examples")
            item = next((row for row in state["examples"] if row.get("id") == example_id), None)
            if item is None:
                raise KeyError("Training example not found.")
            if item.get("status") != "pending_review":
                raise ValueError("Only pending examples can be approved.")
            if item.get("license") not in ALLOWED_LICENSES or not str(item.get("author", "")).strip() or not str(item.get("source", "")).strip():
                raise ValueError("Authorship, origin and an allowed license must be present before approval.")
            findings = risk_findings("\n".join((str(item.get("text", "")), str(item.get("source", "")), str(item.get("author", "")))))
            if findings:
                raise ValueError("Example failed the approval privacy/secret scan: " + ", ".join(findings))
            item["status"] = "approved"
            item["approved_at"] = time.time()
            item["authorship_reviewed"] = True
            item["license_reviewed"] = True
            item["origin_reviewed"] = True
            item["privacy_reviewed"] = True
            _save_state(self.path, state)
            return dict(item)

    def delete(self, example_id: str, data_root: Path | None = None) -> bool:
        with exclusive_file_lock(self.lock):
            state = _read_state(self.path, "examples")
            selected = next((item for item in state["examples"] if item.get("id") == example_id), None)
            if selected is None:
                return False

            exported = selected.get("exported_to")
            root = Path(data_root).expanduser() if data_root is not None else None
            if exported and (root is None or not root.is_dir()):
                raise ValueError("This example was exported; its dataset root is unavailable, so deletion is refused.")

            if root is not None and root.is_dir():
                with exclusive_file_lock(root / ".promotion.lock"):
                    source_id = "user-taught-" + example_id
                    project = _manifest_project_for_item(selected)
                    records_by_split = {}
                    matching_rows = []
                    for split in ("corpus", "validation"):
                        manifest = root / split / "manifest.jsonl"
                        try:
                            rows = read_approved_manifest(manifest, split)
                        except FileNotFoundError:
                            rows = []
                        records_by_split[split] = rows
                        matching_rows.extend(
                            (split, row) for row in rows
                            if row.get("source_id") == source_id and row.get("project") == project
                        )
                    if len(matching_rows) > 1:
                        raise ValueError("Multiple manifest rows match this teaching example; refusing ambiguous deletion.")

                    if not exported and matching_rows:
                        split, row = matching_rows[0]
                        exported = {"split": split, "file": row["file"], "sha256": row["sha256"]}

                    # Recover the narrow interruption window where the content file
                    # was published but the manifest and queue's exported_to marker
                    # were not yet committed.
                    if not exported:
                        raw = str(selected.get("text", "")).encode("utf-8")
                        digest = hashlib.sha256(raw).hexdigest()
                        expected_name = f"user-{example_id}-{digest[:12]}.txt"
                        candidates = []
                        for split in ("corpus", "validation"):
                            candidate = root / split / expected_name
                            try:
                                payload = read_regular_file(candidate, 20_000)
                            except FileNotFoundError:
                                continue
                            if hashlib.sha256(payload).hexdigest() != digest:
                                raise ValueError(
                                    "An interrupted export candidate has a different hash; refusing deletion."
                                )
                            candidates.append((split, expected_name, digest))
                        if len(candidates) > 1:
                            raise ValueError("Interrupted export appears in both splits; refusing ambiguous deletion.")
                        if candidates:
                            split, filename, digest = candidates[0]
                            exported = {"split": split, "file": filename, "sha256": digest}

                    if exported:
                        split = exported.get("split")
                        filename = exported.get("file")
                        expected_sha = exported.get("sha256")
                        if split not in {"corpus", "validation"}:
                            raise ValueError("Export metadata contains an invalid dataset split.")
                        if (not isinstance(filename, str) or Path(filename).name != filename
                                or not filename.endswith(".txt")):
                            raise ValueError("Export metadata contains an unsafe dataset filename.")
                        if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
                            raise ValueError("Export metadata contains an invalid SHA-256.")

                        rows = records_by_split.get(split, [])
                        file_rows = [row for row in rows if row.get("file") == filename]
                        matching_file_rows = [
                            row for row in file_rows
                            if row.get("source_id") == source_id
                            and row.get("project") == project
                        ]
                        if file_rows and not matching_file_rows:
                            raise ValueError("Dataset filename is registered to another source; refusing deletion.")
                        if len(matching_file_rows) > 1:
                            raise ValueError("Multiple manifest rows match the exported filename; refusing deletion.")
                        if matching_file_rows and matching_file_rows[0].get("sha256") != expected_sha:
                            raise ValueError("Dataset manifest hash differs from the approved example; refusing deletion.")

                        payload = None
                        try:
                            payload = read_regular_file(root / split / filename, 20_000)
                        except FileNotFoundError:
                            pass
                        if payload is not None:
                            if hashlib.sha256(payload).hexdigest() != expected_sha:
                                raise ValueError("Dataset file hash differs from the approved example; refusing deletion.")
                            unlink_regular_file(root / split / filename)

                        if matching_file_rows:
                            remaining = [row for row in rows if row.get("file") != filename]
                            manifest_payload = b"".join(
                                json.dumps(row, ensure_ascii=False).encode("utf-8") + b"\n"
                                for row in remaining
                            )
                            write_regular_file(
                                root / split / "manifest.jsonl",
                                manifest_payload,
                                maximum_bytes=64 * 1024 * 1024,
                            )

            state["examples"] = [
                item for item in state["examples"] if item.get("id") != example_id
            ]
            _save_state(self.path, state)
            return True

    def export_approved(self, example_id: str, data_root: Path, split: str) -> dict:
        if split not in {"corpus", "validation"}:
            raise ValueError("Split must be 'corpus' or 'validation'.")
        data_root = Path(data_root).expanduser()
        target = data_root / split
        other = data_root / ("validation" if split == "corpus" else "corpus")
        _private_directory(data_root)
        with exclusive_file_lock(self.lock), exclusive_file_lock(data_root / ".promotion.lock"):
            state = _read_state(self.path, "examples")
            item = next((row for row in state["examples"] if row.get("id") == example_id), None)
            if item is None:
                raise KeyError("Training example not found.")
            if item.get("status") != "approved":
                raise ValueError("Example must be explicitly reviewed and approved before export.")
            if not all(item.get(flag) for flag in (
                "authorship_reviewed", "license_reviewed", "origin_reviewed", "privacy_reviewed"
            )):
                raise ValueError("Authorship, license, origin and privacy review flags are required.")
            _private_directory(target)
            text = str(item["text"])
            findings = risk_findings("\n".join((text, str(item.get("source", "")), str(item.get("author", "")))))
            if findings:
                raise ValueError("Example failed the final privacy/secret scan: " + ", ".join(findings))
            payload = text.encode("utf-8")
            digest = hashlib.sha256(payload).hexdigest()
            source_id = "user-taught-" + item["id"]
            project_id = item.get("project_id")
            if not isinstance(project_id, str) or not project_id.strip():
                raise ValueError("This example has no stable project ID. Re-submit it with /learn add --project OWNER/REPOSITORY before export.")
            project = "user-teaching:" + _normalise_project_id(project_id)
            filename = f"user-{item['id']}-{digest[:12]}.txt"
            destination = target / filename

            current = read_approved_manifest(target / "manifest.jsonl", split)
            other_split = "validation" if split == "corpus" else "corpus"
            other_rows = read_approved_manifest(other / "manifest.jsonl", other_split)
            for row in current:
                if row["source_id"] == source_id:
                    if row["file"] == filename and row["sha256"] == digest and row["project"] == project:
                        item["exported_to"] = {"split": split, "file": filename, "sha256": digest}
                        _save_state(self.path, state)
                        return {"status": "already_exported", "split": split, "file": filename, "sha256": digest}
                    raise ValueError("This approved example is already registered with a different export; refusing a second publication.")

            for row in other_rows:
                if row["source_id"] == source_id or row["project"] == project:
                    raise ValueError(
                        f"Project '{project_id}' is already assigned to {other_split}; examples from one project cannot enter both training and validation."
                    )
                if row["sha256"] == digest:
                    raise ValueError(
                        f"Identical content already exists in {other_split}; refusing to export the same example into {split}."
                    )

            record = {
                "source_id": source_id,
                "project": project,
                "url": "user-provided://" + source_id,
                "revision": "user-confirmed-local-example",
                "license": item["license"],
                "attribution": item["author"],
                "sha256": digest,
                "file": filename,
                "split": split,
                "human_reviewed": True,
                "origin_type": "user_provided",
                "source": item["source"],
                "authorship_reviewed": True,
                "license_reviewed": True,
                "origin_reviewed": True,
                "privacy_reviewed": True,
            }
            validate_manifest_record(record, split, 1)
            if destination.exists():
                existing = read_regular_file(destination, 20_000_000)
                if hashlib.sha256(existing).hexdigest() != digest:
                    raise ValueError("Existing export destination has different content; it was not replaced.")
            else:
                write_new_regular_file(destination, payload, maximum_bytes=20_000)

            manifest_path = target / "manifest.jsonl"
            try:
                manifest_bytes = read_regular_file(manifest_path, 64 * 1024 * 1024)
            except FileNotFoundError:
                manifest_bytes = b""
            if manifest_bytes and not manifest_bytes.endswith(b"\n"):
                raise ValueError("Target manifest has an incomplete final record; export refused.")
            updated = manifest_bytes + json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n"
            write_regular_file(manifest_path, updated, maximum_bytes=64 * 1024 * 1024)
            item["exported_to"] = {"split": split, "file": filename, "sha256": digest}
            _save_state(self.path, state)
            return {"status": "exported", "split": split, "file": filename, "sha256": digest}
