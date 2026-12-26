"""Explicitly collect reviewed source files and manually promote them into a split."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from apollo.dataset import collect_one, read_jsonl, risk_findings, validate_source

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
        if not meta_path.exists():
            print(f"Ignorado: metadados ausentes para {path.name}")
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        try:
            validate_source(meta)
        except (KeyError, ValueError) as exc:
            print(f"REJEITADO: metadados de licença/termos incompletos: {exc}")
            continue
        # Hash e promoção usam o arquivo binário original: read_text() pode
        # converter CRLF em LF conforme a plataforma e invalidar a proveniência.
        try:
            original_bytes = path.read_bytes()
            actual_hash = hashlib.sha256(original_bytes).hexdigest()
        except OSError as exc:
            print(f"REJEITADO: não foi possível ler os bytes originais: {exc}")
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
        previous_splits = {
            old_split for old_key, old_split in known.items()
            if key[0] == old_key[0] or key[1] == old_key[1]
        }
        if previous_splits and split not in previous_splits:
            print("REJEITADO: o mesmo source_id/projeto já está no outro split.")
            continue
        target = DATA / split
        target.mkdir(parents=True, exist_ok=True)
        safe_source = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(meta["source_id"]))[:48].strip("-") or "source"
        destination = target / f"{safe_source}-{meta['sha256'][:12]}.txt"
        if destination.exists():
            print("Arquivo já existe; ignorado.")
            continue
        # Escreve em bytes para preservar CRLF, BOM (se autorizado) e todo
        # o conteúdo que foi efetivamente revisado. Só publica o destino depois
        # de confirmar que os bytes gravados mantêm o mesmo SHA-256.
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            temporary.write_bytes(original_bytes)
            promoted_hash = hashlib.sha256(temporary.read_bytes()).hexdigest()
            if promoted_hash != actual_hash:
                print("REJEITADO: os bytes gravados não preservaram o SHA-256 original.")
                continue
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()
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
        with (target / "manifest.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        known[key] = split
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
