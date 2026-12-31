"""Train Apollo from random initialization, select on independent validation, then run unseen Studio tasks.

Final task results never affect training duration, optimizer settings, or checkpoint selection.
No generated HTML/JavaScript is executed and no external inference API or pretrained weights are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))

from apollo.inference import ApolloInference
from apollo.model import ApolloConfig, estimate_unique_parameter_count
from evaluate import evaluate
from evaluate_code_tasks import evaluate_tasks, load_tasks
from prepare_studio_curriculum_v5 import prepare
from train import train
from experimental.ai_pipeline import ApolloStudioPipeline


TRAINING_PLAN = {
    "max_steps": 120,
    "batch_size": 4,
    "context": 768,
    "width": 96,
    "layers": 4,
    "heads": 4,
    "vocab_size": 1024,
    "learning_rate": 0.00015,
    "dropout": 0.22,
    "weight_decay": 0.05,
    "patience_steps": 40,
    "min_delta": 0.0015,
    "validation_interval": 10,
    "checkpoint_interval": 10,
    "seed": 20261230,
    "device": "auto",
    "selection": "full_deterministic_answer_only_validation_loss",
    "final_evaluation_used_for_training_decisions": False,
}


def load_studio_tasks(path: Path) -> list[dict]:
    """Load creative Studio tasks; their schema is distinct from code-evaluation tasks."""
    required = ("task_id", "project", "split", "origin", "agent", "prompt", "acceptance_criteria", "rubric_checks")
    tasks = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        missing = [key for key in required if not item.get(key)]
        if missing:
            raise ValueError(f"Tarefa Studio incompleta em {path}:{line_number}; campos ausentes: {', '.join(missing)}")
        if item["split"] != "evaluation":
            raise ValueError(f"Split não permitido para tarefa Studio: {item.get('split')}")
        if not isinstance(item["acceptance_criteria"], list) or not isinstance(item["rubric_checks"], dict):
            raise ValueError(f"Critérios inválidos em {path}:{line_number}")
        tasks.append(item)
    if not tasks or len({item["task_id"] for item in tasks}) != len(tasks):
        raise ValueError("Conjunto de tarefas Studio vazio ou com task_id duplicado.")
    return tasks


def training_args(data_root: Path, output: Path, max_steps: int):
    return SimpleNamespace(
        data=str(data_root / "corpus"),
        validation_data=str(data_root / "validation"),
        out=str(output),
        steps=max_steps,
        batch_size=TRAINING_PLAN["batch_size"],
        context=TRAINING_PLAN["context"],
        width=TRAINING_PLAN["width"],
        layers=TRAINING_PLAN["layers"],
        heads=TRAINING_PLAN["heads"],
        vocab_size=TRAINING_PLAN["vocab_size"],
        lr=TRAINING_PLAN["learning_rate"],
        dropout=TRAINING_PLAN["dropout"],
        weight_decay=TRAINING_PLAN["weight_decay"],
        patience_steps=TRAINING_PLAN["patience_steps"],
        min_delta=TRAINING_PLAN["min_delta"],
        resume_lr_policy="checkpoint",
        checkpoint_every=TRAINING_PLAN["checkpoint_interval"],
        checkpoint_reserve_mb=64,
        log_every=TRAINING_PLAN["validation_interval"],
        seed=TRAINING_PLAN["seed"],
        gpu_mode="auto",
        gpu_index=0,
        resume_data_policy="strict",
        resume=False,
        sft_format=True,
    )


def _copy_tree(source: Path, destination: Path):
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)


def _summarize_attempt(result: dict, index: int, phase: str, source_run_id: str | None = None) -> dict:
    stages = []
    for stage in result.get("stages", []):
        metrics = stage.get("generation", {})
        stages.append({
            "agent": stage.get("agent"),
            "status": stage.get("status"),
            "attempt_kind": stage.get("attempt_kind"),
            "checkpoint_step": stage.get("checkpoint_step"),
            "temperature": stage.get("temperature"),
            "tokens_generated": metrics.get("tokens_generated"),
            "useful_text": metrics.get("useful_text"),
            "raw_output_characters": len(stage.get("raw_output", "")),
            "raw_output": stage.get("raw_output", ""),
            "generated_token_ids": metrics.get("generated_token_ids", []),
            "tools": stage.get("tools", []),
            "artifact_created": bool(stage.get("artifact")),
            "video_artifact_created": bool(stage.get("video_artifact")),
            "validation": stage.get("validation"),
            "video": stage.get("video"),
            "error": stage.get("error") or stage.get("render_error"),
            "prompt": stage.get("prompt"),
            "prompt_fit": stage.get("prompt_fit"),
            "previous_output_source_run_id": stage.get("previous_output_source_run_id"),
            "previous_output_text": stage.get("previous_output_text"),
            "previous_output_sha256": stage.get("previous_output_sha256"),
            "previous_output_included": stage.get("prompt_fit", {}).get("previous_output", {}).get("included", False),
        })
    return {
        "attempt": index,
        "phase": phase,
        "source_run_id": source_run_id,
        "checkpoint_step": result.get("model", {}).get("checkpoint_step"),
        "pipeline_generated_success_count": result.get("success_count"),
        "pipeline_generated_success_count_is_not_a_quality_score": True,
        "stages": stages,
        "files": result.get("files"),
        "fixed_content": result.get("fixed_content"),
        "trace_path": result.get("files", {}).get("trace"),
        "refinement_has_prior_outputs": any(stage["previous_output_included"] for stage in stages),
    }


def _previous_outputs(result: dict) -> dict:
    previous = {}
    for stage in result.get("stages", []):
        raw = stage.get("raw_output")
        if isinstance(raw, str) and raw:
            previous[stage["agent"]] = raw
    return previous


def _project_assessment(task: dict, result: dict) -> dict:
    """Separate format validity, static requirement hints, execution and quality."""
    criteria = task.get("rubric_checks", {})
    stages = {stage.get("agent"): stage for stage in result.get("stages", [])}
    assessments = {}
    for role in ("programming", "image", "video"):
        stage = stages.get(role, {})
        raw = stage.get("raw_output", "")
        artifact_path = stage.get("artifact") or stage.get("video_artifact")
        artifact_text = ""
        if artifact_path and Path(artifact_path).is_file() and Path(artifact_path).suffix.lower() != ".mp4":
            artifact_text = Path(artifact_path).read_text(encoding="utf-8", errors="replace")
        haystack = (raw + "\n" + artifact_text).casefold()
        checks = {marker: marker.casefold() in haystack for marker in criteria.get(role, [])}
        status = stage.get("status", "missing")
        if role == "programming":
            if status == "generated_syntax_valid":
                validity_status = "html_structure_and_js_syntax_valid"
            elif status == "generated_not_syntax_checked":
                validity_status = "html_structure_valid_js_syntax_not_checked"
            else:
                validity_status = "invalid_or_missing"
            valid = status == "generated_syntax_valid"
            functionality = "not_tested_no_verified_sandbox"
        elif role == "image":
            valid = status == "generated_validated_svg"
            validity_status = "svg_validated" if valid else "invalid_or_missing"
            functionality = "not_behavioral_content_human_visual_review_required"
        else:
            valid = status in {"storyboard_generated", "video_rendered_from_model_storyboard"}
            validity_status = "storyboard_json_valid" if valid else "invalid_or_missing"
            functionality = (
                "renderer_executed_from_model_json_fixed_2d_primitives"
                if stage.get("video_artifact") else "renderer_not_completed"
            )
        assessments[role] = {
            "validity": {
                "status": validity_status,
                "pipeline_stage_status": status,
                "validation": stage.get("validation"),
                "valid_format_for_count": valid,
            },
            "static_requirement_hints": {
                "kind": "literal_substring_heuristic_not_semantic_or_functional",
                "checks": checks,
                "matches": sum(checks.values()),
                "total": len(checks),
            },
            "functionality": {
                "status": functionality,
                "generated_code_executed": False,
                "functional_tests_run": 0,
            },
            "quality": {
                "status": "not_independently_rated",
                "reason": "No independent human rubric review was performed; structural validity and literal keyword presence are not quality scores.",
            },
            "tools": stage.get("tools", []),
            "error": stage.get("error") or stage.get("render_error"),
            "raw_output_characters": len(raw),
        }
    return {
        "task_id": task.get("task_id"),
        "project": task.get("project"),
        "split": task.get("split"),
        "agents": assessments,
        "format_valid_stage_count": sum(
            value["validity"]["valid_format_for_count"]
            for value in assessments.values()
        ),
        "format_valid_stage_count_is_not_functionality_or_quality": True,
        "functional_project_status": "not_verified_without_sandbox_and_runtime_tests",
        "quality_status": "not_independently_rated",
    }


def run(revision: str, workspace: Path, max_steps: int, include_flappy: bool = False) -> dict:
    workspace = workspace.expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    if any(workspace.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a non-empty workspace: {workspace}")

    started = time.perf_counter()
    data_summary = prepare(revision)
    data_root = TRAINING / "data_v5"
    training_root = workspace / "training"
    training_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root = training_root / "apollo-studio-model"
    expected_params = estimate_unique_parameter_count(
        vocab_size=TRAINING_PLAN["vocab_size"],
        context=TRAINING_PLAN["context"],
        width=TRAINING_PLAN["width"],
        layers=TRAINING_PLAN["layers"],
    )

    # Training duration and checkpoint selection depend only on the predeclared
    # maximum step count and the independent deterministic validation split.
    training_summary = train(training_args(data_root, checkpoint_root, max_steps))
    latest_checkpoint = checkpoint_root / "checkpoint.pt"
    best_checkpoint = checkpoint_root / "best_checkpoint.pt"
    tokenizer_path = checkpoint_root / "tokenizer.json"
    for required_path in (latest_checkpoint, best_checkpoint, tokenizer_path):
        if not required_path.is_file():
            raise RuntimeError(f"Training did not produce required file: {required_path}")

    latest_validation = evaluate(
        data_root / "corpus", data_root / "validation", latest_checkpoint,
        gpu_mode="auto", gpu_index=0,
    )
    best_validation = evaluate(
        data_root / "corpus", data_root / "validation", best_checkpoint,
        gpu_mode="auto", gpu_index=0,
    )
    selected_checkpoint = best_checkpoint
    selected_state = __import__("torch").load(
        selected_checkpoint, map_location="cpu", weights_only=True
    )
    latest_state = __import__("torch").load(
        latest_checkpoint, map_location="cpu", weights_only=True
    )
    config = ApolloConfig(**selected_state["config"])
    inference = ApolloInference(selected_checkpoint, gpu_mode="auto", gpu_index=0)
    pipeline = ApolloStudioPipeline(selected_checkpoint, gpu_mode="auto", gpu_index=0)

    # The preparer reads final prompts before training only for textual leakage auditing.
    # No final prompt is sent to inference until this validation-only checkpoint selection is complete.
    simple_task = load_studio_tasks(TRAINING / "evaluation" / "fundamentals_tasks.jsonl")[0]
    flappy_task = load_studio_tasks(TRAINING / "evaluation" / "studio_tasks.jsonl")[0] if include_flappy else None
    code_tasks = load_tasks(TRAINING / "evaluation" / "code_tasks.jsonl") if include_flappy else []

    attempt_root = workspace / "studio-attempts"
    attempt_root.mkdir(parents=True, exist_ok=True)
    attempts = []
    project_assessments = {}

    simple_baseline = pipeline.run(simple_task["prompt"], attempt_root)
    simple_baseline_summary = _summarize_attempt(simple_baseline, 1, "simple_baseline")
    attempts.append(simple_baseline_summary)
    simple_previous = _previous_outputs(simple_baseline)
    simple_refinement = pipeline.run(
        simple_task["prompt"], attempt_root,
        previous_outputs=simple_previous,
        source_run_id=simple_baseline["run_id"],
    )
    attempts.append(_summarize_attempt(
        simple_refinement, 2, "simple_refinement_with_actual_prior_outputs",
        source_run_id=simple_baseline["run_id"],
    ))
    project_assessments[simple_task["task_id"]] = {
        "baseline": _project_assessment(simple_task, simple_baseline),
        "refinement": _project_assessment(simple_task, simple_refinement),
        "refinement_input": {
            "source_run_id": simple_baseline["run_id"],
            "agents_with_nonempty_previous_output": sorted(simple_previous),
            "sha256_by_agent": {
                role: hashlib.sha256(value.encode("utf-8")).hexdigest()
                for role, value in simple_previous.items()
            },
            "passed_verbatim_to_same_agent": True,
            "used_for_training_or_checkpoint_selection": False,
        },
    }

    if include_flappy:
        flappy_baseline = pipeline.run(flappy_task["prompt"], attempt_root)
        attempts.append(_summarize_attempt(flappy_baseline, 3, "flappy_baseline"))
        flappy_previous = _previous_outputs(flappy_baseline)
        flappy_refinement = pipeline.run(
            flappy_task["prompt"], attempt_root,
            previous_outputs=flappy_previous,
            source_run_id=flappy_baseline["run_id"],
        )
        attempts.append(_summarize_attempt(
            flappy_refinement, 4, "flappy_refinement_with_actual_prior_outputs",
            source_run_id=flappy_baseline["run_id"],
        ))
        project_assessments[flappy_task["task_id"]] = {
            "baseline": _project_assessment(flappy_task, flappy_baseline),
            "refinement": _project_assessment(flappy_task, flappy_refinement),
            "refinement_input": {
                "source_run_id": flappy_baseline["run_id"],
                "agents_with_nonempty_previous_output": sorted(flappy_previous),
                "sha256_by_agent": {
                    role: hashlib.sha256(value.encode("utf-8")).hexdigest()
                    for role, value in flappy_previous.items()
                },
                "passed_verbatim_to_same_agent": True,
                "used_for_training_or_checkpoint_selection": False,
            },
        }

    # Optional code/Flappy eval runs only after validation-only checkpoint selection.
    code_results = []
    if include_flappy:
        code_evaluation_path = workspace / "heldout-code-evaluation.json"
        code_results = evaluate_tasks(inference, code_tasks, code_evaluation_path)

    unique_parameters = inference.parameters
    tensor_value_sum = sum(int(value.numel()) for value in selected_state["model"].values())
    bundled_training_root = workspace / "training"
    _copy_tree(TRAINING / "studio_curriculum_v5", bundled_training_root / "studio_curriculum_v5")
    dataset_bundle = bundled_training_root / "data_v5"
    dataset_bundle.mkdir(parents=True, exist_ok=True)
    _copy_tree(data_root / "corpus", dataset_bundle / "corpus")
    _copy_tree(data_root / "validation", dataset_bundle / "validation")
    shutil.copy2(data_root / "studio-sft-curriculum-summary.json", dataset_bundle / "studio-sft-curriculum-summary.json")
    evaluation_bundle = bundled_training_root / "evaluation"
    evaluation_bundle.mkdir(parents=True, exist_ok=True)
    for filename in ("studio_tasks.jsonl", "fundamentals_tasks.jsonl", "code_tasks.jsonl"):
        shutil.copy2(TRAINING / "evaluation" / filename, evaluation_bundle / filename)

    report = {
        "status": "completed_from_scratch_training_and_unseen_creative_evaluation",
        "revision": revision,
        "data": data_summary,
        "data_policy": {
            "third_party_sources": 0,
            "pretrained_weights": False,
            "external_inference_api": False,
            "training_origin": "AI-assisted original Apollo curriculum, MIT-licensed; pinned MIT references used conceptually only",
            "conceptual_reference_sources": data_summary.get("conceptual_reference_licenses", []),
            "human_reviewed": False,
            "validation_projects_separate": True,
            "final_tasks_separate": True,
            "strict_document_coverage": True,
            "secret_scan": "passed (heuristic)",
        },
        "architecture": config.to_dict(),
        "estimated_unique_parameters": unique_parameters,
        "state_dict_tensor_value_sum_including_tied_aliases": tensor_value_sum,
        "expected_architecture_parameters": expected_params,
        "checkpoint_selection": {
            "metric": training_summary.get("selection_metric", "full deterministic validation loss"),
            "selected": "best_checkpoint.pt",
            "best_step": int(selected_state["step"]),
            "latest_step": int(latest_state["step"]),
            "best_validation": best_validation,
            "latest_validation": latest_validation,
            "best_loss_from_training": training_summary.get("best_validation_loss"),
            "best_step_from_training": training_summary.get("best_checkpoint_step"),
            "validation_used_for_training_stopping": True,
            "final_task_results_used_for_selection_or_duration": False,
        },
        "training_plan": TRAINING_PLAN,
        "sft_supervision": {
            "prompt_tokens_are_context_only": True,
            "loss_targets": "answer_tokens_and_eos_only",
            "prompt_format_matches_studio_role_prompt_and_output_marker": True,
        },
        "training_summary": training_summary,
        "device": str(inference.device),
        "selected_checkpoint_path": str(selected_checkpoint),
        "selected_checkpoint_bytes": selected_checkpoint.stat().st_size,
        "latest_checkpoint_path": str(latest_checkpoint),
        "latest_checkpoint_bytes": latest_checkpoint.stat().st_size,
        "tokenizer_bytes": tokenizer_path.stat().st_size,
        "selected_checkpoint_relative_path": "training/apollo-studio-model/best_checkpoint.pt",
        "latest_checkpoint_relative_path": "training/apollo-studio-model/checkpoint.pt",
        "tokenizer_relative_path": "training/apollo-studio-model/tokenizer.json",
        "final_task_protocol": {
            "final_task_prompts_read_before_training_for_leakage_audit": True,
            "final_task_prompts_sent_to_inference_after_checkpoint_selection": True,
            "tasks_used_for_training": False,
            "tasks_used_for_validation_or_early_stop": False,
            "tasks_used_to_tune_parameters": False,
            "baseline_and_refinement": True,
            "flappy_tested": bool(include_flappy),
            "flappy_deferred_until_simple_task_review": not include_flappy,
            "refinement_requires_actual_previous_raw_output": True,
            "refinement_rounds": 1,
            "projects": project_assessments,
            "assessment_note": "Format validity, literal substring hints, functionality and human quality review are separate. Static hints are not semantic tests.",
            "code_task_evaluation": {
                "status": "deferred_until_simple_project_review" if not include_flappy else "completed_after_checkpoint_selection",
                "tasks": len(code_results),
                "non_empty_responses": sum(bool(item.get("response", "").strip()) for item in code_results),
                "python_syntax_passed": sum(item.get("syntax", {}).get("syntax_ok") is True for item in code_results),
                "functional_tests_run": 0,
                "warning": "Syntax checks are not functional correctness; code tasks are deferred during the first SFT pilot.",
            },
        },
        "attempts": attempts,
        "generated_code_executed": False,
        "gameplay_verified": False,
        "functional_tests_run": 0,
        "quality": {
            "status": "not_independently_rated",
            "reason": "No independent human rubric review was performed; format validity and keyword coverage are not quality measurements.",
        },
        "security": {
            "cross_site_generation_guard": "loopback + exact Host + exact Origin + Sec-Fetch-Site same-origin + X-Apollo-Studio-Request; no CORS",
            "html_scan_is_sandbox": False,
            "generated_html_executed": False,
            "note": "No generated HTML/JS was executed. Static checks and node --check do not provide isolation.",
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "limitations": [
            "All Studio roles share one small text-only ApolloLM checkpoint.",
            "Image output is Apollo-authored SVG text; no neural image model exists in this pipeline.",
            "Video storyboard choices come from Apollo; Pillow/FFmpeg render fixed 2D primitives and text panels, not neural video.",
            "Project functionality cannot be proven without a verified disposable sandbox.",
            "Visual, gameplay and advertising quality remain unscored without independent human review.",
            "This is an experimental micro-corpus training run, not broad general-purpose pretraining.",
        ],
    }
    report_path = workspace / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    archive = workspace / "apollo-studio-sft-v5-small-experiment.zip"
    report["bundle"] = {
        "file_name": archive.name,
        "contains": [
            "latest and best checkpoints plus tokenizer",
            "full train/validation reports and checkpoint comparison",
            "source curriculum, pinned MIT licenses, manifests and source hashes",
            "new unseen final-task definitions",
            "baseline and refinement raw outputs, prompts, token IDs, hashes and traces",
            "generated artifacts only when actually produced",
            "separate validity, static hints, functionality and quality assessments",
        ],
    }
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(workspace.rglob("*")):
            if path.is_file() and path != archive:
                bundle.write(path, path.relative_to(workspace).as_posix())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--include-flappy", action="store_true",
                        help="Only use after the simple held-out project has been reviewed.")
    args = parser.parse_args()
    if not 20 <= args.max_steps <= 300:
        raise SystemExit("--max-steps must be between 20 and 300 for this SFT pilot.")
    result = run(args.revision, Path(args.workspace), args.max_steps, include_flappy=args.include_flappy)
    return 0 if result["status"] == "completed_from_scratch_training_and_unseen_creative_evaluation" else 1


if __name__ == "__main__":
    raise SystemExit(main())
