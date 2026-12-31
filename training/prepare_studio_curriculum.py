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
        ("programming.txt", "apollo-studio-train-programming-v1", "apollo-studio-train-programming-project"),
        ("visual.txt", "apollo-studio-train-visual-v1", "apollo-studio-train-visual-project"),
        ("storyboard.txt", "apollo-studio-train-storyboard-v1", "apollo-studio-train-storyboard-project"),
        ("programming_particles.txt", "apollo-train-particles-v3", "bioluminescent-aquarium-training-project"),
        ("programming_performance.txt", "apollo-train-performance-v3", "weather-station-panel-training-project"),
        ("programming_stateful.txt", "apollo-train-stateful-v3", "automated-greenhouse-training-project"),
        ("visual_infographic.txt", "apollo-train-infographic-v3", "water-cycle-infographic-training-project"),
        ("visual_accessibility.txt", "apollo-train-accessibility-v3", "botanical-garden-signage-training-project"),
        ("storyboard_launch.txt", "apollo-train-launch-v3", "digital-drawing-table-campaign-training-project"),
        ("storyboard_explainer.txt", "apollo-train-explainer-v3", "battery-recycling-explainer-training-project"),
    ),
    "validation": (
        ("programming.txt", "apollo-studio-validation-programming-v1", "apollo-studio-validation-programming-project"),
        ("visual.txt", "apollo-studio-validation-visual-v1", "apollo-studio-validation-visual-project"),
        ("storyboard.txt", "apollo-studio-validation-storyboard-v1", "apollo-studio-validation-storyboard-project"),
        ("programming_dataflow.txt", "apollo-val-dataflow-v3", "urban-sensor-dataflow-validation-project"),
        ("visual_architecture.txt", "apollo-val-architecture-v3", "civic-pavilion-cover-validation-project"),
        ("storyboard_museum.txt", "apollo-val-museum-v3", "science-museum-ad-validation-project"),
        ("programming_terrain.txt", "apollo-val-terrain-v3", "terrain-observatory-validation-project"),
        ("visual_transit.txt", "apollo-val-transit-v3", "transit-map-cover-validation-project"),
        ("storyboard_planetarium.txt", "apollo-val-planetarium-v3", "planetarium-ad-validation-project"),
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


REFERENCE_SOURCES = (
    {
        "project": "mrdoob/three.js",
        "revision": "88a99efe17046e89692d1fc35299628a79a994d8",
        "license": "MIT",
        "license_path": "training/studio_curriculum/THIRD_PARTY_LICENSES/THREEJS-MIT.txt",
        "license_sha256": "500464a439fd4c569a950381447048264fed645340a9b63be29e50332a364e27",
        "copyright_marker": "Copyright © 2010-2026 three.js authors",
        "repository": "https://github.com/mrdoob/three.js",
        "commit_url": "https://github.com/mrdoob/three.js/commit/88a99efe17046e89692d1fc35299628a79a994d8",
        "files": {
            "examples/webgl_animation_keyframes.html": "53bd066f80f652fe18cc89fb5fee8bb2d27ff886",
            "examples/webgl_interactive_cubes.html": "cd582ce98660e87770202132cb808fc8bd356c37",
            "examples/webgl_geometry_shapes.html": "4af1760097187941479b3a574cc61563a82c96c9",
            "examples/webgl_lights_hemisphere.html": "468332740b9c45d2fa311c93e98d1f42988317f1",
        },
        "use": "conceitos de tempo de animação, raycasting, geometria, câmera e iluminação; nenhum arquivo upstream foi copiado",
    },
    {
        "project": "phaserjs/phaser",
        "revision": "f23171b8caf432b53c2600fe4bfdb40a608ea08e",
        "license": "MIT",
        "license_path": "training/studio_curriculum/THIRD_PARTY_LICENSES/PHASER-MIT.txt",
        "license_sha256": "c3a9ba7e38d4ef33dccf5fdd1046655c63df06714f84776118fe406f43db5cf2",
        "copyright_marker": "Copyright (c) 2026 Richard Davey, Phaser Studio Inc.",
        "repository": "https://github.com/phaserjs/phaser",
        "commit_url": "https://github.com/phaserjs/phaser/commit/f23171b8caf432b53c2600fe4bfdb40a608ea08e",
        "files": {
            "src/physics/arcade/components/Velocity.js": "211d97a3c583083eafda291a0c8d32755bf61bc3",
            "src/physics/arcade/components/Acceleration.js": "12b06e1be959b7fbe18d504b59c4dd35404301ff",
            "src/physics/arcade/components/Gravity.js": "c37fed61bc0c07f3ce7bad82417c22e8b6d4efb4",
            "src/physics/arcade/components/Bounce.js": "7b2f771fc388b2ffa89269e8dbd8b4802aa5a40c",
        },
        "use": "conceitos gerais de velocidade, aceleração, gravidade e restituição; Phaser é um framework 2D",
    },
    {
        "project": "motion-canvas/motion-canvas",
        "revision": "7b91435c301d530351dcf5ebb91dd139c002e405",
        "license": "MIT",
        "license_path": "training/studio_curriculum/THIRD_PARTY_LICENSES/MOTION-CANVAS-MIT.txt",
        "license_sha256": "b3f12201916c5d478263cd210cf17f3d0c007d03bd574e0b77cac6307953068e",
        "copyright_marker": "Copyright (c) 2022 motion-canvas",
        "repository": "https://github.com/motion-canvas/motion-canvas",
        "commit_url": "https://github.com/motion-canvas/motion-canvas/commit/7b91435c301d530351dcf5ebb91dd139c002e405",
        "files": {
            "packages/core/src/flow/sequence.ts": "853e6bcea82ba8842409f3747bb619f40b542052",
            "packages/core/src/transitions/fadeTransition.ts": "99116ecea306486e4b5a5617b5db88ba4e65cd52",
            "packages/core/src/tweening/interpolationFunctions.ts": "4c9cbcb5f530e8dc06cb656d418c630c07cf5120",
        },
        "use": "conceitos de sequência temporal, transição e interpolação; nenhum código ou asset foi copiado",
    },
)

def _verify_reference_licenses() -> list[dict]:
    verified = []
    for source in REFERENCE_SOURCES:
        license_path = REPOSITORY_ROOT / source["license_path"]
        content = read_regular_file(license_path, 100_000)
        license_text = content.decode("utf-8", errors="strict")
        digest = hashlib.sha256(content).hexdigest()
        if digest != source["license_sha256"]:
            raise ValueError(f"MIT license hash mismatch for {source['project']}.")
        if source["copyright_marker"] not in license_text:
            raise ValueError(f"MIT license copyright marker missing for {source['project']}.")
        if "Permission is hereby granted" not in license_text or "THE SOFTWARE IS PROVIDED" not in license_text:
            raise ValueError(f"MIT grant/disclaimer missing for {source['project']}.")
        verified.append({
            **source,
            "license_verified": True,
        })
    return verified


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
    verified_references = _verify_reference_licenses()
    summary = {
        "status": "prepared_original_project_curriculum",
        "origin_type": "project_authored",
        "revision": revision,
        "license": "MIT",
        "license_path": "training/studio_curriculum/LICENSE",
        "license_sha256": license_sha,
        "third_party_sources": 0,
        "conceptual_reference_sources": verified_references,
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
        for filename, source_id, project in entries:
            role = Path(filename).stem
            source_relative = Path("training/studio_curriculum") / split.replace("corpus", "train") / filename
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
                "authorship": "AI-assisted original instructional content prepared for Apollo IA; technical concepts checked against pinned MIT references, but no upstream code, prose, demos, artwork, models, textures or assets copied. Not independently human-reviewed.",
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
