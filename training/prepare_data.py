"""Explicitly collect reviewed source files and manually promote them into a split."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from apollo.dataset import MAX_BYTES, collect_one, read_jsonl, risk_findings, validate_source
from apollo.safe_files import (
    exclusive_file_lock, read_regular_file, write_new_regular_file, write_regular_file,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def collect(manifest_path: Path, source_id: str | None = None):
    sources = read_jsonl(manifest_path)
    selected = [row for row in sources if source_id is None or row.get("source_id") == source_id]
    if not selected:
        raise SystemExit("No matching source record.")
    if source_id is None and len(selected) != 1:
        raise SystemExit("Collect exactly one source at a time using --source-id.")
    meta = collect_one(selected[0], DATA / "inbox")
    print(json.dumps({k: meta[k] for k in ("source_id", "project", "license", "sha256", "inbox_file", "review_status")}, indent=2))


def approved_source_ids() -> dict[tuple[str, str], str]:
    found = {}
    for directory in (DATA / "corpus", DATA / "validation"):
        for item in read_jsonl(directory / "manifest.jsonl"):
            found[(str(item.get("source_id", "")), str(item.get("project", "")))] = directory.name
    return found


def review():
    inbox = DATA / "inbox"
    candidates = sorted(inbox.glob("*.txt"))
    if not candidates:
        print("Inbox vazia. Colete uma fonte aprovada primeiro.")
        return
    known = approved_source_ids()
    for path in candidates:
        meta_path = path.with_suffix(path.suffix + ".json")
        try:
            meta_raw = read_regular_file(meta_path, 256_000)
        except FileNotFoundError:
            print(f"Ignorado: metadados ausentes para {path.name}")
            continue
        except OSError:
            print(f"REJEITADO: metadados são link simbólico, instáveis ou não são arquivo regular: {meta_path.name}")
            continue
        try:
            meta = json.loads(meta_raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            print(f"REJEITADO: metadados inválidos para {path.name}")
            continue
        if not isinstance(meta, dict):
            print(f"REJEITADO: metadados precisam ser um objeto JSON: {meta_path.name}")
            continue
        try:
            validate_source(meta)
        except (KeyError, ValueError) as exc:
            print(f"REJEITADO: metadados de licença/termos incompletos: {exc}")
            continue
        if meta.get("inbox_file") != path.name:
            print(f"REJEITADO: metadados não correspondem ao arquivo {path.name}.")
            continue
        # Read through a pinned parent directory descriptor; do not follow a
        # symlink swapped in after listing the inbox.
        try:
            original_bytes = read_regular_file(path, MAX_BYTES)
            actual_hash = hashlib.sha256(original_bytes).hexdigest()
        except OSError:
            print(f"REJEITADO: arquivo da inbox é symlink, instável ou não é regular: {path.name}")
            continue
        if actual_hash != meta.get("sha256"):
            print("REJEITADO: hash do arquivo não corresponde aos metadados.")
            continue
        try:
            text = original_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            print("REJEITADO: o arquivo deixou de ser UTF-8 válido.")
            continue
        findings = risk_findings(text)
        print(f"\nFonte: {meta.get('project')} | {meta.get('revision')} | {meta.get('license')}")
        print(f"Atribuição: {meta.get('attribution')}")
        print(f"SHA-256: {actual_hash}")
        if findings:
            print("REJEITADO: indicadores de segredos/dados pessoais: " + ", ".join(findings))
            continue
        key = (str(meta.get("source_id", "")), str(meta.get("project", "")))
        print("Prévia (até 350 caracteres):")
        print(text[:350].replace("\x00", "�"))
        choice = input("Promover para treino [t], validação independente [v] ou ignorar [Enter]? ").strip().lower()
        if choice not in ("t", "v"):
            continue
        split = "corpus" if choice == "t" else "validation"

        # The global cooperative lock serializes reviewers that use this code.
        # Re-read both manifests while holding it so two reviewers cannot
        # approve the same project into different splits concurrently.
        published_destination = False
        try:
            with exclusive_file_lock(DATA / ".promotion.lock"):
                current = approved_source_ids()
                previous_splits = {
                    old_split for old_key, old_split in current.items()
                    if key[0] == old_key[0] or key[1] == old_key[1]
                }
                if previous_splits and split not in previous_splits:
                    print("REJEITADO: o mesmo source_id/projeto já está no outro split.")
                    continue

                target = DATA / split
                target.mkdir(parents=True, exist_ok=True)
                safe_source = re.sub(
                    r"[^a-zA-Z0-9_-]+", "-", str(meta["source_id"])
                )[:48].strip("-") or "source"
                destination = target / f"{safe_source}-{meta['sha256'][:12]}.txt"
                manifest_path = target / "manifest.jsonl"

                # Read and validate the existing manifest before publishing
                # a dataset file. A malformed or symlinked manifest blocks approval.
                try:
                    manifest_bytes = read_regular_file(manifest_path, 64 * 1024 * 1024)
                except FileNotFoundError:
                    manifest_bytes = b""
                if manifest_bytes and not manifest_bytes.endswith(b"\n"):
                    raise ValueError("Manifesto termina em registro incompleto; aprovação interrompida.")
                if manifest_bytes:
                    for line_number, line in enumerate(manifest_bytes.decode("utf-8").splitlines(), 1):
                        if line.strip():
                            try:
                                json.loads(line)
                            except json.JSONDecodeError as exc:
                                raise ValueError(
                                    f"Manifesto inválido na linha {line_number}; aprovação interrompida."
                                ) from exc

                try:
                    write_new_regular_file(destination, original_bytes, maximum_bytes=MAX_BYTES)
                    published_destination = True
                except FileExistsError:
                    print("Arquivo de destino já existe; nada foi sobrescrito.")
                    continue

                record = {
                    "source_id": meta["source_id"],
                    "project": meta["project"],
                    "url": meta["url"],
                    "revision": meta["revision"],
                    "license": meta["license"],
                    "attribution": meta["attribution"],
                    "sha256": meta["sha256"],
                    "file": destination.name,
                    "split": split,
                    "human_reviewed": True,
                }
                updated_manifest = manifest_bytes + (
                    json.dumps(record, ensure_ascii=False) + "\n"
                ).encode("utf-8")
                # Full manifest replacement is atomic; no partial line is visible.
                write_regular_file(
                    manifest_path, updated_manifest, maximum_bytes=64 * 1024 * 1024
                )
                known[key] = split
        except OSError as exc:
            print(f"REJEITADO: gravação segura não foi concluída ({type(exc).__name__}).")
            if published_destination:
                print("O conteúdo pode ter ficado sem entrada no manifesto; o treino recusará esse arquivo até reconciliação manual.")
            continue
        except ValueError as exc:
            print(f"REJEITADO: manifesto inválido ou incompleto: {exc}")
            continue
        print(f"Aprovado para {split}: {destination.name}")


def main():
    parser = argparse.ArgumentParser(description="Apollo source intake; explicit approval, no crawling.")
    subs = parser.add_subparsers(dest="action", required=True)
    fetch = subs.add_parser("collect", help="Download one exact, pre-reviewed source file")
    fetch.add_argument("--manifest", default=str(DATA / "sources.jsonl"))
    fetch.add_argument("--source-id")
    subs.add_parser("review", help="Review and promote one file to train or validation")
    args = parser.parse_args()
    if args.action == "collect":
        collect(Path(args.manifest), args.source_id)
    else:
        review()


if __name__ == "__main__":
    main()
