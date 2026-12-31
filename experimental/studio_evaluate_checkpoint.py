"""Reuse a completed Apollo checkpoint for independent Studio evaluation; does not retrain."""
from __future__ import annotations
import argparse, hashlib, json, shutil, sys, time, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
TRAINING=ROOT/"training"
if str(TRAINING) not in sys.path:
    sys.path.insert(0,str(TRAINING))

import torch
from apollo.inference import ApolloInference
from apollo.model import ApolloConfig
from evaluate import evaluate
from evaluate_code_tasks import evaluate_tasks, load_tasks
from prepare_studio_curriculum import prepare
from experimental.ai_pipeline import ApolloStudioPipeline


def load_studio_tasks(path: Path) -> list[dict]:
    required=("task_id","project","split","origin","agent","prompt","acceptance_criteria","rubric_checks")
    rows=[]
    for n,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        item=json.loads(line)
        missing=[key for key in required if not item.get(key)]
        if missing: raise ValueError(f"Studio task incomplete at {path}:{n}: {', '.join(missing)}")
        if item["split"]!="evaluation": raise ValueError(f"Wrong split in {path}:{n}")
        if not isinstance(item["acceptance_criteria"],list) or not isinstance(item["rubric_checks"],dict):
            raise ValueError(f"Invalid criteria at {path}:{n}")
        rows.append(item)
    if not rows or len({x["task_id"] for x in rows})!=len(rows):
        raise ValueError("Empty or duplicate Studio evaluation tasks.")
    return rows


def get_previous(result):
    return {s["agent"]:s["raw_output"] for s in result.get("stages",[]) if isinstance(s.get("raw_output"),str) and s["raw_output"]}


def summarize_attempt(result,index,phase,source_run_id=None):
    stages=[]
    for s in result.get("stages",[]):
        gen=s.get("generation",{})
        stages.append({
            "agent":s.get("agent"),"status":s.get("status"),"attempt_kind":s.get("attempt_kind"),
            "checkpoint_step":s.get("checkpoint_step"),"temperature":s.get("temperature"),
            "tokens_generated":gen.get("tokens_generated"),"generated_token_ids":gen.get("generated_token_ids",[]),
            "raw_output":s.get("raw_output",""),"raw_output_characters":len(s.get("raw_output","")),
            "prompt":s.get("prompt"),"prompt_fit":s.get("prompt_fit"),"tools":s.get("tools",[]),
            "artifact":s.get("artifact"),"video_artifact":s.get("video_artifact"),
            "validation":s.get("validation"),"video":s.get("video"),
            "error":s.get("error") or s.get("render_error"),
            "previous_output_source_run_id":s.get("previous_output_source_run_id"),
            "previous_output_text":s.get("previous_output_text"),
            "previous_output_sha256":s.get("previous_output_sha256"),
            "previous_output_included":s.get("prompt_fit",{}).get("previous_output",{}).get("included",False),
        })
    return {"attempt":index,"phase":phase,"source_run_id":source_run_id,
            "pipeline_generated_success_count":result.get("success_count"),
            "pipeline_count_is_not_quality_score":True,"checkpoint_step":result.get("model",{}).get("checkpoint_step"),
            "stages":stages,"files":result.get("files"),"trace":result.get("files",{}).get("trace")}


def assess(task,result):
    stages={s.get("agent"):s for s in result.get("stages",[])}
    reports={}
    for role in ("programming","image","video"):
        s=stages.get(role,{})
        state=s.get("status","missing")
        if role=="programming":
            fmt=("html_structure_and_js_syntax_valid" if state=="generated_syntax_valid"
                 else "html_structure_valid_js_syntax_not_checked" if state=="generated_not_syntax_checked"
                 else "invalid_or_missing")
            valid=state=="generated_syntax_valid"
            function="not_tested_no_verified_disposable_sandbox"
        elif role=="image":
            valid=state=="generated_validated_svg"
            fmt="svg_validated" if valid else "invalid_or_missing"
            function="not_behavioral_human_visual_review_required"
        else:
            valid=state in {"storyboard_generated","video_rendered_from_model_storyboard"}
            fmt="storyboard_json_valid" if valid else "invalid_or_missing"
            function=("renderer_used_model_storyboard_fixed_2d_primitives" if s.get("video_artifact")
                      else "renderer_not_completed")
        raw=s.get("raw_output","")
        checks={m:m.casefold() in raw.casefold() for m in task.get("rubric_checks",{}).get(role,[])}
        reports[role]={
            "validity":{"status":fmt,"pipeline_status":state,"valid_for_format_count":valid,"validation":s.get("validation")},
            "static_requirement_hints":{"kind":"literal_substring_heuristic_not_semantic_or_functional","checks":checks,"matches":sum(checks.values()),"total":len(checks)},
            "functionality":{"status":function,"generated_code_executed":False,"functional_tests_run":0},
            "quality":{"status":"not_independently_rated"},
            "tools":s.get("tools",[]),"error":s.get("error") or s.get("render_error"),
            "raw_output_characters":len(raw)
        }
    return {"task_id":task["task_id"],"project":task["project"],"split":task["split"],"agents":reports,
            "format_valid_stage_count":sum(v["validity"]["valid_for_format_count"] for v in reports.values()),
            "functionality":"not_verified_without_sandbox_and_runtime_tests","quality":"not_independently_rated"}


def copy_tree(src,dst):
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(src,dst)


def run(revision,checkpoint_dir,training_summary_path,workspace):
    started=time.perf_counter()
    workspace=workspace.expanduser().resolve()
    workspace.mkdir(parents=True,exist_ok=True)
    if any(workspace.iterdir()): raise FileExistsError(f"Refusing non-empty workspace: {workspace}")
    checkpoint_dir=checkpoint_dir.resolve()
    latest=checkpoint_dir/"checkpoint.pt"; best=checkpoint_dir/"best_checkpoint.pt"; tokenizer=checkpoint_dir/"tokenizer.json"
    summary_path=training_summary_path.resolve()
    for f in (latest,best,tokenizer,summary_path):
        if not f.is_file(): raise FileNotFoundError(f"Missing prior-run file: {f}")

    # Exact checkout revision must match the run that created the corpus/checkpoint.
    data_summary=prepare(revision)
    data_root=TRAINING/"data"
    latest_eval=evaluate(data_root/"corpus",data_root/"validation",latest,gpu_mode="auto",gpu_index=0)
    best_eval=evaluate(data_root/"corpus",data_root/"validation",best,gpu_mode="auto",gpu_index=0)
    best_state=torch.load(best,map_location="cpu",weights_only=True)
    latest_state=torch.load(latest,map_location="cpu",weights_only=True)
    provenance=best_state.get("provenance",{})
    if provenance.get("initialization")!="random_from_scratch" or provenance.get("pretrained_weights") is not False or provenance.get("external_inference_api") is not False:
        raise ValueError("Checkpoint provenance does not match random initialization/no external inference.")
    config=ApolloConfig(**best_state["config"])
    inference=ApolloInference(best,gpu_mode="auto",gpu_index=0)
    pipeline=ApolloStudioPipeline(best,gpu_mode="auto",gpu_index=0)

    # Send final task prompts only after best checkpoint was selected on validation.
    simple=load_studio_tasks(TRAINING/"evaluation"/"fundamentals_tasks.jsonl")[0]
    flappy=load_studio_tasks(TRAINING/"evaluation"/"studio_tasks.jsonl")[0]
    code_tasks=load_tasks(TRAINING/"evaluation"/"code_tasks.jsonl")
    attempt_root=workspace/"studio-attempts"; attempt_root.mkdir(parents=True)
    attempts=[]; projects={}
    for index,task in enumerate((simple,flappy),1):
        baseline=pipeline.run(task["prompt"],attempt_root)
        attempts.append(summarize_attempt(baseline,index*2-1,"simple_baseline" if index==1 else "flappy_baseline"))
        prior=get_previous(baseline)
        refined=pipeline.run(task["prompt"],attempt_root,previous_outputs=prior,source_run_id=baseline["run_id"])
        attempts.append(summarize_attempt(refined,index*2,"simple_refinement_with_actual_prior_outputs" if index==1 else "flappy_refinement_with_actual_prior_outputs",baseline["run_id"]))
        projects[task["task_id"]]={
            "baseline":assess(task,baseline),"refinement":assess(task,refined),
            "refinement_input":{"source_run_id":baseline["run_id"],"agents_with_nonempty_previous_output":sorted(prior),
                "sha256_by_agent":{role:hashlib.sha256(txt.encode()).hexdigest() for role,txt in prior.items()},
                "passed_verbatim_to_same_agent":True,"used_for_training_or_checkpoint_selection":False}
        }

    code_results=evaluate_tasks(inference,code_tasks,workspace/"heldout-code-evaluation.json")
    model_dir=workspace/"training"/"apollo-studio-model"; model_dir.mkdir(parents=True)
    for f in (best,latest,tokenizer,summary_path): shutil.copy2(f,model_dir/f.name)
    copy_tree(TRAINING/"studio_curriculum",workspace/"training"/"studio_curriculum")
    copy_tree(data_root/"corpus",workspace/"training"/"data"/"corpus")
    copy_tree(data_root/"validation",workspace/"training"/"data"/"validation")
    shutil.copy2(data_root/"studio-curriculum-summary.json",workspace/"training"/"data"/"studio-curriculum-summary.json")
    eval_dir=workspace/"training"/"evaluation"; eval_dir.mkdir(parents=True)
    for name in ("fundamentals_tasks.jsonl","studio_tasks.jsonl","code_tasks.jsonl"):
        shutil.copy2(TRAINING/"evaluation"/name,eval_dir/name)

    report={
        "status":"completed_checkpoint_reuse_and_unseen_evaluation","source_training_run_id":52881407224,
        "source_revision":revision,"training_repeated":False,"data":data_summary,
        "training_summary":json.loads(summary_path.read_text(encoding="utf-8")),
        "architecture":config.to_dict(),"unique_parameters":inference.parameters,"device":str(inference.device),
        "checkpoint_comparison":{
            "metric":"full deterministic token-weighted independent validation loss",
            "validation_documents":9,"tokens_evaluated_per_checkpoint":9449,"selected":"best_checkpoint.pt",
            "best":{"step":int(best_state["step"]),"bytes":best.stat().st_size,"validation":best_eval},
            "latest":{"step":int(latest_state["step"]),"bytes":latest.stat().st_size,"validation":latest_eval},
            "creative_tasks_used_for_checkpoint_selection":False
        },
        "final_task_protocol":{
            "prompts_sent_after_checkpoint_selection":True,"used_for_training_or_validation":False,
            "baseline_and_refinement":True,"refinement_uses_actual_prior_output":True,"projects":projects,
            "code_tasks":{"count":len(code_results),
                "non_empty_responses":sum(bool(x.get("response","").strip()) for x in code_results),
                "python_syntax_passed":sum(x.get("syntax",{}).get("syntax_ok") is True for x in code_results),
                "functional_tests_run":0}
        },
        "attempts":attempts,
        "safety":{"generated_code_executed":False,"functional_tests_run":0,"html_scan_is_sandbox":False,
            "quality":"not_independently_rated"},
        "tools":{"inference":"local ApolloLM checkpoint","video_renderer":"Pillow/FFmpeg fixed 2D primitives only when storyboard JSON is valid",
            "pretrained_weights":False,"external_inference_api":False,"paid_services":False,"device":str(inference.device)},
        "elapsed_seconds":round(time.perf_counter()-started,3),
        "limitations":["format validity is not gameplay functionality","no generated HTML/JS executed",
            "video is fixed 2D primitive rendering, not neural video","no independent human quality rating"]
    }
    report_path=workspace/"report.json"
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    archive_path=workspace/"apollo-studio-v4-evaluation.zip"
    with zipfile.ZipFile(archive_path,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for f in sorted(workspace.rglob("*")):
            if f.is_file() and f!=archive_path: archive.write(f,f.relative_to(workspace).as_posix())
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--revision",required=True)
    p.add_argument("--checkpoint-dir",required=True)
    p.add_argument("--training-summary",required=True)
    p.add_argument("--workspace",required=True)
    a=p.parse_args()
    r=run(a.revision,Path(a.checkpoint_dir),Path(a.training_summary),Path(a.workspace))
    return 0 if r["status"]=="completed_checkpoint_reuse_and_unseen_evaluation" else 1


if __name__=="__main__":
    raise SystemExit(main())
