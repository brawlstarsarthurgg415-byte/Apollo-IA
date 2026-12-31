"""Run the three real Studio roles against the CI's tiny from-scratch checkpoint."""
import argparse
import json
from pathlib import Path

from experimental.ai_pipeline import ApolloStudioPipeline

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--prompt",default="Crie um Flappy Bird 3D simples com visual espacial, capa e anúncio curto.")
    args=parser.parse_args()
    output=Path(args.out).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    pipeline=ApolloStudioPipeline(args.checkpoint,gpu_mode="auto",gpu_index=0)
    result=pipeline.run(args.prompt,output)
    stages=[]
    for stage in result["stages"]:
        generation=stage.get("generation",{})
        stages.append({
            "agent":stage["agent"],
            "status":stage["status"],
            "checkpoint_step":stage["checkpoint_step"],
            "prompt_tokens":generation.get("prompt_tokens"),
            "tokens_generated":generation.get("tokens_generated"),
            "useful_text":generation.get("useful_text"),
            "raw_output_characters":len(stage.get("raw_output","")),
            "error":stage.get("error") or stage.get("render_error"),
            "tools":stage.get("tools",[]),
        })
        if stage["checkpoint"]!=result["model"]["checkpoint"]:
            raise RuntimeError("Studio role used a different checkpoint.")
        if "prompt" not in stage or not stage["prompt"]:
            raise RuntimeError("Studio did not record the effective model prompt.")
        if not isinstance(generation,dict) or "max_new_tokens" not in generation:
            raise RuntimeError("Studio did not preserve Apollo generation metrics.")
        token_ids=generation.get("generated_token_ids")
        if not isinstance(token_ids,list) or len(token_ids)!=generation.get("tokens_generated"):
            raise RuntimeError("Studio did not preserve the exact generated token sequence.")
    summary={
        "status":"real_local_model_probe_completed",
        "model":result["model"],
        "stage_count":len(stages),
        "stages":stages,
        "valid_artifacts":result["success_count"],
        "total_artifacts_expected":3,
        "warning":"This is a real ApolloLM inference integration check, not a creative quality benchmark. It does not execute generated code.",
        "trace":result["files"]["trace"],
        "archive":result["files"]["archive"],
    }
    (output/"ci-model-probe.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if len(stages)!=3 or result["model"]["checkpoint_step"]<1:
        raise RuntimeError("Expected three role calls using a trained checkpoint.")
    if result["success_count"]==0:
        print("EXPECTED_LIMITATION: Apollo's current checkpoint produced no validated creative artifact; no fallback was substituted.")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
