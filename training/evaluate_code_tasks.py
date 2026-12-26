"""Evaluate a separate synthetic code-task set. Candidate code is never executed."""
import argparse
import ast
import json
import re
from pathlib import Path

from apollo.inference import ApolloInference


def extract_python_candidate(response):
    fence = chr(96) * 3
    pattern = re.escape(fence) + r"(?:python|py)?\s*\n(.*?)\n" + re.escape(fence)
    match = re.search(pattern, response, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    text = response.strip()
    return text if text.startswith(("def ", "class ", "import ", "from ")) else ""


def inspect_python_syntax(response):
    candidate = extract_python_candidate(response)
    if not candidate:
        return {"status": "no_python_block", "syntax_ok": None}
    try:
        ast.parse(candidate)
        return {"status": "parsed", "syntax_ok": True}
    except SyntaxError as exc:
        return {"status": "syntax_error", "syntax_ok": False, "line": exc.lineno, "message": str(exc.msg)}


def load_tasks(path):
    tasks = []
    required = ("task_id", "project", "split", "origin", "language", "prompt", "acceptance_criteria")
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if any(not item.get(key) for key in required):
            raise ValueError(f"Tarefa incompleta em {path}:{line_number}")
        if item["split"] != "evaluation":
            raise ValueError(f"Split não permitido para avaliação: {item.get('split')}")
        tasks.append(item)
    if not tasks or len({item["task_id"] for item in tasks}) != len(tasks):
        raise ValueError("Conjunto de avaliação vazio ou com task_id duplicado.")
    return tasks


def evaluate_tasks(model, tasks, output_path):
    results = []
    for item in tasks:
        response = model.generate(
            "Resolva a tarefa de programação. Retorne solução concisa e explique pressupostos.\n\n" + item["prompt"],
            max_new_tokens=192, temperature=0.0,
        )
        syntax = inspect_python_syntax(response) if item["language"] == "python" else {
            "status": "not_checked", "syntax_ok": None
        }
        results.append({
            "task_id": item["task_id"], "project": item["project"], "split": item["split"],
            "response": response, "response_characters": len(response), "syntax": syntax,
            "functional_tests": "not_run_no_verified_sandbox", "human_review": "required",
        })
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "status": "generated_responses_only",
        "checkpoint": str(model.checkpoint_path), "checkpoint_step": model.checkpoint_step,
        "tasks": results,
        "summary": {
            "tasks": len(results),
            "non_empty_responses": sum(bool(item["response"].strip()) for item in results),
            "python_syntax_checked": sum(item["syntax"]["syntax_ok"] is not None for item in results),
            "python_syntax_passed": sum(item["syntax"]["syntax_ok"] is True for item in results),
            "functional_tests_run": 0,
        },
        "warning": "Syntax parsing is not functional correctness. Candidate code was not executed.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tasks", default="evaluation/code_tasks.jsonl")
    parser.add_argument("--output", default="runs/code-evaluation/results.json")
    parser.add_argument("--gpu-mode", choices=("auto", "one", "two"), default="auto")
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()
    tasks = load_tasks(args.tasks)
    model = ApolloInference(args.checkpoint, args.gpu_mode, args.gpu_index)
    results = evaluate_tasks(model, tasks, args.output)
    print(json.dumps({
        "tasks": len(results),
        "non_empty_responses": sum(bool(item["response"].strip()) for item in results),
        "python_syntax_checked": sum(item["syntax"]["syntax_ok"] is not None for item in results),
        "python_syntax_passed": sum(item["syntax"]["syntax_ok"] is True for item in results),
        "functional_tests_run": 0,
        "output": str(Path(args.output).expanduser()),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
