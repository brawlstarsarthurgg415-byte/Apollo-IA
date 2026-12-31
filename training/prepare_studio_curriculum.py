"""Prepare the first-party Apollo Studio curriculum through the training validator."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from apollo.dataset import risk_findings
from apollo.safe_files import read_regular_file, write_regular_file
from train import validate_split

TRAINING_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = TRAINING_ROOT.parent
CURRICULUM_ROOT = TRAINING_ROOT / "studio_curriculum"
DATA_ROOT = TRAINING_ROOT / "data"
APPROVAL_BASIS = (
    "Explicit maintainer request dated 2026-12-30 to prepare and train original Apollo Studio curriculum."
)
SPLITS = {
    "corpus": (
        ("programming", "apollo-studio-train-programming-v1", "apollo-studio-train-programming-project"),
        ("visual", "apollo-studio-train-visual-v1", "apollo-studio-train-visual-project"),
        ("storyboard", "apollo-studio-train-storyboard-v1", "apollo-studio-train-storyboard-project"),
    ),
    "validation": (
        ("programming", "apollo-studio-validation-programming-v1", "apollo-studio-validation-programming-project"),
        ("visual", "apollo-studio-validation-visual-v1", "apollo-studio-validation-visual-project"),
        ("storyboard", "apollo-studio-validation-storyboard-v1", "apollo-studio-validation-storyboard-project"),
    ),
}


def _verify_license() -> tuple[bytes, str]:
    license_path = CURRICULUM_ROOT / "LICENSE"
    content = read_regular_file(license_path, 100_000)
    text = content.decode("utf-8", errors="strict")
    if "MIT License" not in text or "Permission is hereby granted, free of charge" not in text:
        raise ValueError("The project curriculum license is not the expected MIT license.")
    if "THE SOFTWARE IS PROVIDED" not in text:
        raise ValueError("The MIT warranty disclaimer is missing.")
    return content, hashlib.sha256(content).hexdigest()


def _validate_revision(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError("--revision must be a pinned 40-character Git commit SHA.")
    try:
        result = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Could not verify the checked-out Git revision locally.") from exc
    actual = result.stdout.strip().lower()
    if actual != value:
        raise ValueError(
            f"--revision {value} does not match the checked-out commit {actual}; refusing unpinned curriculum origin."
        )
    return actual


def prepare(revision: str) -> dict:
    revision = _validate_revision(revision)
    _license_bytes, license_sha = _verify_license()
    reference_license_path = CURRICULUM_ROOT / "THIRD_PARTY_LICENSES" / "THREEJS-MIT.txt"
    reference_license = read_regular_file(reference_license_path, 100_000)
    reference_license_text = reference_license.decode("utf-8", errors="strict")
    if "MIT License" not in reference_license_text or "Copyright © 2010-2026 three.js authors" not in reference_license_text:
        raise ValueError("The pinned Three.js reference MIT license does not match the audited source.")
    reference_license_sha = hashlib.sha256(reference_license).hexdigest()
    summary = {
        "status": "prepared_original_project_curriculum",
        "origin_type": "project_authored",
        "revision": revision,
        "license": "MIT",
        "license_path": "training/studio_curriculum/LICENSE",
        "license_sha256": license_sha,
        "third_party_sources": 0,
        "conceptual_reference_sources": [{
            "project": "mrdoob/three.js",
            "revision": "88a99efe17046e89692d1fc35299628a79a994d8",
            "license": "MIT",
            "license_path": "training/studio_curriculum/THIRD_PARTY_LICENSES/THREEJS-MIT.txt",
            "license_sha256": reference_license_sha,
            "documentation": "https://github.com/mrdoob/three.js/blob/88a99efe17046e89692d1fc35299628a79a994d8/docs/llms-full.txt",
            "use": "conceptual reference only; no upstream code, prose, or assets copied into the corpus",
        }],
        "human_reviewed": False,
        "maintainer_scope_approved": True,
        "approval_basis": APPROVAL_BASIS,
        "splits": {},
    }

    for split, entries in SPLITS.items():
        destination_root = DATA_ROOT / split
        destination_root.mkdir(parents=True, exist_ok=True)
        rows = []
        entry_summaries = []
        for role, source_id, project in entries:
            source_relative = Path("training/studio_curriculum") / split.replace("corpus", "train") / f"{role}.txt"
            source_path = REPOSITORY_ROOT / source_relative
            source_bytes = read_regular_file(source_path, 1_000_000)
            source_text = source_bytes.decode("utf-8", errors="strict")
            findings = risk_findings(source_text)
            if findings:
                raise ValueError(
                    f"Original curriculum file failed the privacy/secret scan: {source_relative}: {', '.join(findings)}"
                )
            digest = hashlib.sha256(source_bytes).hexdigest()
            output_name = f"studio-{role}.txt"
            output_path = destination_root / output_name
            write_regular_file(output_path, source_bytes, maximum_bytes=1_000_000)
            row = {
                "source_id": source_id,
                "project": project,
                "split": split,
                "license": "MIT",
                "attribution": "AI-assisted original instructional examples drafted for Apollo IA in this task; no third-party code, datasets, or assets copied.",
                "url": "apollo-project://" + source_relative.as_posix(),
                "revision": revision,
                "sha256": digest,
                "file": output_name,
                "human_reviewed": False,
                "origin_type": "project_authored",
                "source_path": source_relative.as_posix(),
                "license_path": "training/studio_curriculum/LICENSE",
                "license_sha256": license_sha,
                "authorship": "AI-assisted original instructional examples drafted for Apollo IA; concepts checked against pinned Three.js documentation, but no upstream code, prose, or assets copied. Not independently human-reviewed.",
                "approval_basis": APPROVAL_BASIS,
                "origin_revision": revision,
                "maintainer_scope_approved": True,
                "license_verified": True,
                "origin_verified": True,
                "privacy_scan_status": "passed",
            }
            rows.append(row)
            entry_summaries.append({
                "role": role,
                "source_path": source_relative.as_posix(),
                "dataset_file": output_name,
                "bytes": len(source_bytes),
                "sha256": digest,
                "project": project,
                "privacy_scan": "passed",
            })

        manifest = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
        write_regular_file(
            destination_root / "manifest.jsonl",
            manifest.encode("utf-8"),
            maximum_bytes=1_000_000,
        )
        summary["splits"][split] = {
            "documents": len(rows),
            "projects": [row["project"] for row in rows],
            "files": entry_summaries,
            "manifest": str((destination_root / "manifest.jsonl").relative_to(TRAINING_ROOT)),
        }

    train_docs, validation_docs = validate_split(DATA_ROOT / "corpus", DATA_ROOT / "validation")
    summary["validated_by_existing_pipeline"] = True
    summary["training_documents"] = len(train_docs)
    summary["validation_documents"] = len(validation_docs)
    summary["training_bytes"] = sum(len(row[1].encode("utf-8")) for row in train_docs)
    summary["validation_bytes"] = sum(len(row[1].encode("utf-8")) for row in validation_docs)
    summary["evaluation_tasks_path"] = [
        "training/evaluation/fundamentals_tasks.jsonl",
        "training/evaluation/studio_tasks.jsonl",
    ]
    summary["evaluation_is_separate"] = True
    output = DATA_ROOT / "studio-curriculum-summary.json"
    write_regular_file(
        output,
        json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8"),
        maximum_bytes=1_000_000,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Pinned Git commit containing the curriculum source files.")
    args = parser.parse_args()
    result = prepare(args.revision)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
