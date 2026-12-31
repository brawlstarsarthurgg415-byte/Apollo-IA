"""Explicitly collect reviewed source files and manually promote them into a split."""
import argparse
import hashlib
import json
import os
import re
import stat
from pathlib import Path

from apollo.dataset import (
    MAX_BYTES, collect_one, document_content_fingerprints, normalize_project_id,
    read_jsonl, read_approved_manifest, risk_findings, validate_manifest_record, validate_source,
)
from apollo.safe_files import (
    exclusive_file_lock, read_regular_file, unlink_regular_file, write_new_regular_file, write_regular_file,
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
    """Return existing identities and fail if any trainer identity crosses splits."""
    found = {}
    sources_by_split = {"corpus": set(), "validation": set()}
    projects_by_split = {"corpus": set(), "validation": set()}
    for directory in (DATA / "corpus", DATA / "validation"):
        for item in read_approved_manifest(directory / "manifest.jsonl", directory.name):
            source_id = item["source_id"]
            project_id = normalize_project_id(item["project"])
            sources_by_split[directory.name].add(source_id)
            projects_by_split[directory.name].add(project_id)
            found[(source_id, project_id)] = directory.name

    source_overlap = sources_by_split["corpus"] & sources_by_split["validation"]
    project_overlap = projects_by_split["corpus"] & projects_by_split["validation"]
    if source_overlap or project_overlap:
        identities = sorted(
            [f"source_id:{value}" for value in source_overlap]
            + [f"project:{value}" for value in project_overlap]
        )
        raise ValueError(
            "The existing manifests contain source/project identities in both training and validation: "
            + ", ".join(identities[:5])
        )
    return found


def _split_content_fingerprints(directory: Path) -> dict[str, set[str]]:
    """Read every split .txt file using the same byte/text fingerprints as train.py."""
    directory = Path(directory)
    try:
        root_info = directory.lstat()
    except FileNotFoundError:
        return {}
    if not stat.S_ISDIR(root_info.st_mode):
        raise ValueError(f"Dataset split path is not a real directory: {directory}")

    fingerprints = {}

    def walk_error(error):
        raise error

    for current, directories, filenames in os.walk(
        directory, topdown=True, followlinks=False, onerror=walk_error
    ):
        current_path = Path(current)
        for name in list(directories):
            info = (current_path / name).lstat()
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError(
                    f"Dataset contains a non-directory or symbolic-link directory: {current_path / name}"
                )
        for name in filenames:
            if not name.lower().endswith(".txt"):
                continue
            path = current_path / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Dataset text entry is not a regular file: {path}")
            raw = read_regular_file(path, 20_000_000)
            try:
                decoded = raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Dataset text entry is not valid UTF-8: {path}") from exc
            fingerprints[path.relative_to(directory).as_posix()] = document_content_fingerprints(
                hashlib.sha256(raw).hexdigest(), decoded
            )
    return fingerprints


def _assert_existing_splits_independent(data_root: Path) -> None:
    """Reject any pre-existing exact-content overlap before promotion or recovery."""
    train = _split_content_fingerprints(Path(data_root) / "corpus")
    validation = _split_content_fingerprints(Path(data_root) / "validation")
    train_index = {}
    for filename, hashes in train.items():
        for digest in hashes:
            train_index.setdefault(digest, []).append(filename)
    collisions = []
    for validation_name, hashes in validation.items():
        for digest in hashes:
            for train_name in train_index.get(digest, []):
                collisions.append((train_name, validation_name))
    if collisions:
        details = [f"{train_name} ↔ {validation_name}" for train_name, validation_name in collisions[:5]]
        raise ValueError(
            "Existing training/validation directories already contain identical content: "
            + ", ".join(details)
        )


def _assert_no_cross_split_content(
    data_root: Path, split: str, candidate: bytes, candidate_name: str
) -> None:
    """Refuse exact byte or decoded-text overlap with any file in the opposite split."""
    other_split = "validation" if split == "corpus" else "corpus"
    try:
        decoded = candidate.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("Candidate is not valid UTF-8; cross-split content check refused.") from exc
    candidate_hashes = document_content_fingerprints(hashlib.sha256(candidate).hexdigest(), decoded)
    existing = _split_content_fingerprints(Path(data_root) / other_split)
    collisions = [name for name, hashes in existing.items() if candidate_hashes & hashes]
    if collisions:
        raise ValueError(
            f"Identical content for {candidate_name} already exists in {other_split}: "
            + ", ".join(sorted(collisions)[:5])
        )


def _source_slug(source_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", str(source_id))[:48].strip("-") or "source"


def recover_inbox_orphans(manifest_path: Path, inbox: Path) -> int:
    """Rebuild missing sidecars only from one matching reviewed source registry row.

    Recovered metadata is explicitly marked and still requires the normal human
    preview/approval path. It is never promoted to a training split here.
    """
    sources = read_jsonl(manifest_path)
    recovered = 0
    for candidate in sorted(inbox.glob("*.txt")):
        sidecar = candidate.with_suffix(candidate.suffix + ".json")
        if sidecar.exists():
            continue
        try:
            content = read_regular_file(candidate, MAX_BYTES)
        except OSError as exc:
            print(f"REJEITADO: órfão da inbox não é um arquivo regular estável ({candidate.name}): {exc}")
            continue
        digest = hashlib.sha256(content).hexdigest()
        matches = []
        for source in sources:
            try:
                _host, suffix = validate_source(source)
            except (KeyError, TypeError, ValueError):
                continue
            expected = f"{_source_slug(source['source_id'])}-{digest[:12]}{suffix}.txt"
            if candidate.name == expected:
                matches.append((source, suffix))
        if len(matches) != 1:
            reason = "nenhuma fonte revisada corresponde" if not matches else "mais de uma fonte corresponde"
            print(f"ÓRFÃO NÃO RECUPERADO: {candidate.name}; {reason}. O arquivo foi preservado.")
            continue
        source, suffix = matches[0]
        metadata = dict(source)
        metadata.update({
            "sha256": digest,
            "downloaded_at": "recovered-after-interruption",
            "original_extension": suffix,
            "inbox_file": candidate.name,
            "review_status": "pending_human_review",
            "recovered_after_interruption": True,
            "recovery_warning": (
                "Metadados reconstruídos por correspondência do nome/hash parcial com sources.jsonl; "
                "confirme autoria, licença, origem, revisão dos termos e privacidade antes da aprovação."
            ),
        })
        try:
            write_new_regular_file(
                sidecar,
                json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"),
                maximum_bytes=256_000,
            )
        except (OSError, ValueError) as exc:
            print(f"RECUPERAÇÃO INCOMPLETA: {candidate.name}; sidecar não publicado: {exc}")
            continue
        print(f"Metadados recuperados para {candidate.name}; permanece pendente de revisão humana.")
        recovered += 1
    return recovered


def recover_published_orphans(data_root: Path) -> int:
    """Offer manifest repair only when the exact inbox bytes and provenance sidecar remain."""
    recovered = 0
    inbox = data_root / "inbox"
    for split in ("corpus", "validation"):
        directory = data_root / split
        if not directory.is_dir():
            continue
        manifest_path = directory / "manifest.jsonl"
        try:
            records = read_approved_manifest(manifest_path, split)
            manifest_bytes = read_regular_file(manifest_path, 64 * 1024 * 1024)
        except FileNotFoundError:
            records, manifest_bytes = [], b""
        except (OSError, ValueError) as exc:
            print(f"RECUPERAÇÃO BLOQUEADA: manifesto de {split} inválido/inseguro: {exc}")
            continue
        registered = {row["file"] for row in records}
        for published in sorted(directory.glob("*.txt")):
            if published.name in registered:
                continue
            try:
                content = read_regular_file(published, MAX_BYTES)
            except OSError as exc:
                print(f"ÓRFÃO PUBLICADO NÃO RECUPERADO: {published.name}; arquivo inseguro: {exc}")
                continue
            digest = hashlib.sha256(content).hexdigest()
            matches = []
            for sidecar in sorted(inbox.glob("*.txt.json")):
                try:
                    meta = json.loads(read_regular_file(sidecar, 256_000).decode("utf-8"))
                    if not isinstance(meta, dict) or meta.get("sha256") != digest:
                        continue
                    validate_source(meta)
                    inbox_name = meta.get("inbox_file")
                    if not isinstance(inbox_name, str) or Path(inbox_name).name != inbox_name:
                        continue
                    inbox_bytes = read_regular_file(inbox / inbox_name, MAX_BYTES)
                    if hashlib.sha256(inbox_bytes).hexdigest() != digest:
                        continue
                    matches.append(meta)
                except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
            if len(matches) != 1:
                print(
                    f"ÓRFÃO PUBLICADO NÃO RECUPERADO: {published.name}; "
                    "não existe uma única origem inbox verificável. Arquivo preservado."
                )
                continue
            meta = matches[0]
            prompt = (
                f"Arquivo órfão {split}/{published.name} corresponde a "
                f"{meta['project']} ({meta['license']}). Confirma que revisou autoria, licença, "
                "origem e privacidade e que aprovou este split? [s/N] "
            )
            if input(prompt).strip().lower() != "s":
                print(f"Manifesto não alterado para {published.name}.")
                continue
            try:
                with exclusive_file_lock(data_root / ".promotion.lock"):
                    current = approved_source_ids()
                    _assert_existing_splits_independent(data_root)
                    project_id = normalize_project_id(meta["project"])
                    other_splits = {
                        old_split for (source_id, project), old_split in current.items()
                        if source_id == meta["source_id"] or project == project_id
                    }
                    if any(old_split != split for old_split in other_splits):
                        raise ValueError("A mesma fonte/projeto já aparece no outro split.")
                    _assert_no_cross_split_content(data_root, split, content, published.name)
                    refreshed = read_approved_manifest(manifest_path, split)
                    if any(row["file"] == published.name for row in refreshed):
                        print(f"Já reconciliado por outra instância: {published.name}.")
                        continue
                    record = {
                        "source_id": meta["source_id"], "project": meta["project"],
                        "url": meta["url"], "revision": meta["revision"],
                        "license": meta["license"], "attribution": meta["attribution"],
                        "sha256": digest, "file": published.name, "split": split,
                        "human_reviewed": True,
                        "license_verified": meta["license_verified"],
                        "terms_reviewed": meta["terms_reviewed"],
                        "robots_reviewed": meta["robots_reviewed"],
                        "privacy_reviewed": meta["privacy_reviewed"],
                        "approved": meta["approved"], "recovered_after_interruption": True,
                    }
                    validate_manifest_record(record, split, len(refreshed) + 1)
                    # Rebuild from the latest complete manifest under the cooperative lock.
                    manifest_bytes = read_regular_file(manifest_path, 64 * 1024 * 1024) if manifest_path.exists() else b""
                    updated = manifest_bytes + json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n"
                    write_regular_file(manifest_path, updated, maximum_bytes=64 * 1024 * 1024)
            except (OSError, ValueError) as exc:
                print(f"RECUPERAÇÃO DO MANIFESTO FALHOU para {published.name}: {exc}")
                continue
            print(f"Manifesto reconciliado para {split}/{published.name}; revisão humana registrada.")
            recovered += 1
    return recovered


def recover(manifest_path: Path):
    inbox_count = recover_inbox_orphans(manifest_path, DATA / "inbox")
    manifest_count = recover_published_orphans(DATA)
    print(
        f"Recuperação encerrada: {inbox_count} sidecar(s) reconstruído(s), "
        f"{manifest_count} manifesto(s) reconciliado(s). Nada foi promovido sem confirmação."
    )


def review():
    inbox = DATA / "inbox"
    candidates = sorted(inbox.glob("*.txt"))
    if not candidates:
        print("Inbox vazia. Colete uma fonte aprovada primeiro.")
        return
    try:
        approved_source_ids()  # fail early if either existing manifest has invalid records
    except (OSError, ValueError) as exc:
        detail = str(exc)
        if "ends with an incomplete record" in detail:
            detail = "Manifesto termina em registro incompleto; aprovação interrompida."
        print(f"REJEITADO: manifesto existente inválido/inseguro; revisão bloqueada: {detail}")
        return
    for path in candidates:
        meta_path = path.with_suffix(path.suffix + ".json")
        try:
            meta_raw = read_regular_file(meta_path, 256_000)
        except FileNotFoundError:
            print(f"ÓRFÃO: metadados ausentes para {path.name}; execute 'python prepare_data.py recover' para tentar recuperar com a fonte revisada.")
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
        if meta.get("recovered_after_interruption"):
            print("AVISO: metadados reconstruídos após interrupção; confirme a origem e os termos de forma independente.")
        print(f"SHA-256: {actual_hash}")
        if findings:
            print("REJEITADO: indicadores de segredos/dados pessoais: " + ", ".join(findings))
            continue
        try:
            key = (str(meta.get("source_id", "")), normalize_project_id(meta.get("project")))
        except ValueError as exc:
            print(f"REJEITADO: metadados sem identificador de projeto válido: {exc}")
            continue
        print("Prévia (até 350 caracteres):")
        print(text[:350].replace("\x00", "�"))
        choice = input("Treino [t], validação independente [v], excluir exemplo [d] ou ignorar [Enter]? ").strip().lower()
        if choice == "d":
            try:
                unlink_regular_file(path)
                try:
                    unlink_regular_file(meta_path)
                except FileNotFoundError:
                    pass
                print(f"Exemplo removido da inbox: {path.name}")
            except OSError as exc:
                print(f"EXCLUSÃO RECUSADA para {path.name}: {exc}")
            continue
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
                _assert_existing_splits_independent(DATA)
                previous_splits = {
                    old_split for old_key, old_split in current.items()
                    if key[0] == old_key[0] or key[1] == old_key[1]
                }
                if any(old_split != split for old_split in previous_splits):
                    print("REJEITADO: o mesmo source_id/projeto já está no outro split.")
                    continue
                try:
                    _assert_no_cross_split_content(DATA, split, original_bytes, path.name)
                except ValueError as exc:
                    print(f"REJEITADO: {exc}")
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
                # Validate the complete schema, value types, provenance and duplicates
                # before publishing content into the training/validation directory.
                read_approved_manifest(manifest_path, split)
                try:
                    manifest_bytes = read_regular_file(manifest_path, 64 * 1024 * 1024)
                except FileNotFoundError:
                    manifest_bytes = b""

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
                        "license_verified": meta["license_verified"],
                        "terms_reviewed": meta["terms_reviewed"],
                        "robots_reviewed": meta["robots_reviewed"],
                        "privacy_reviewed": meta["privacy_reviewed"],
                        "approved": meta["approved"],
                }
                validate_manifest_record(record, split, 1)
                updated_manifest = manifest_bytes + (
                    json.dumps(record, ensure_ascii=False) + "\n"
                ).encode("utf-8")
                # Full manifest replacement is atomic; no partial line is visible.
                write_regular_file(
                    manifest_path, updated_manifest, maximum_bytes=64 * 1024 * 1024
                )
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
    subs.add_parser("review", help="Review, promote or delete one inbox file")
    recover_cmd = subs.add_parser("recover", help="Recover inbox sidecars or reconcile published manifest orphans")
    recover_cmd.add_argument("--manifest", default=str(DATA / "sources.jsonl"))
    args = parser.parse_args()
    if args.action == "collect":
        collect(Path(args.manifest), args.source_id)
    elif args.action == "recover":
        recover(Path(args.manifest))
    else:
        review()


if __name__ == "__main__":
    main()
