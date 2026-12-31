import json
import tempfile
import threading
import time
import unittest
import urllib.request
import urllib.error
from http.server import ThreadingHTTPServer
from pathlib import Path

from experimental.ai_pipeline import (
    ApolloStudioPipeline, RunManager, parse_storyboard, render_video,
    safe_output_file, validate_game_html, validate_svg,
)
from experimental.studio_server import make_handler

GAME = """<!doctype html><html><body><canvas id="g"></canvas><script>const gl=document.querySelector("canvas").getContext("webgl");window.addEventListener("keydown",()=>{});function loop(){requestAnimationFrame(loop)}loop()</script></body></html>"""
SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 80"><title>Voo</title><rect width="120" height="80" fill="#101a33"/><circle cx="60" cy="40" r="18" fill="#e7c45a"/><text x="5" y="12" fill="#fff">VOE</text></svg>"""
BOARD = {
    "title": "Voo",
    "scenes": [
        {"background": "#101a33", "accent": "#e7c45a", "headline": "Voe", "caption": "Desvie", "shape": "bird", "motion": "rise"},
        {"background": "#17284d", "accent": "#50e0bf", "headline": "Mais alto", "caption": "Jogue", "shape": "gate", "motion": "slide"},
    ],
}

class FakeConfig:
    context = 512
    def to_dict(self):
        return {"vocab_size": 260, "context": 512, "width": 8, "layers": 1, "heads": 2}

class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))

class FakeModel:
    def __init__(self):
        self.checkpoint_path = Path("/tmp/fake-apollo/checkpoint.pt")
        self.checkpoint_step = 12
        self.parameters = 9000
        self.device = "cpu"
        self.config = FakeConfig()
        self.checkpoint_provenance = {
            "initialization": "random_from_scratch",
            "pretrained_weights": False,
            "external_inference_api": False,
            "source": "test_fixture_declared",
        }
        self.tokenizer = FakeTokenizer()
        self.last_generation = {}
        self.calls = 0
    def generate(self, prompt, max_new_tokens, temperature):
        self.calls += 1
        if "agente de programação" in prompt:
            candidate = GAME
        elif "agente visual" in prompt:
            candidate = SVG
        else:
            candidate = json.dumps(BOARD, ensure_ascii=False)
        candidate_bytes = candidate.encode("utf-8")
        generated_bytes = candidate_bytes[:max_new_tokens]
        output = generated_bytes.decode("utf-8", errors="ignore")
        self.last_generation = {
            "tokens_generated": len(output.encode("utf-8")),
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "checkpoint_step": 12,
            "useful_text": bool(output.strip()),
            "raw_output": output,
            "output_truncated_by_token_budget": len(generated_bytes) < len(candidate_bytes),
        }
        return output

class AIPipelineValidationTests(unittest.TestCase):
    def test_programming_output_is_model_authored_and_only_parsed(self):
        source, script, report = validate_game_html(GAME)
        self.assertIn("requestAnimationFrame", script)
        self.assertTrue(report["canvas_present"])
        self.assertFalse(report["runtime_executed_by_studio"])
        self.assertIn("<html", source)

    def test_agent_prompt_is_never_silently_truncated_to_fit_context(self):
        pipeline = ApolloStudioPipeline.__new__(ApolloStudioPipeline)
        pipeline.model = FakeModel()
        pipeline.lock = threading.Lock()
        oversized_task = "Flappy " + ("tema neon " * 200)
        with self.assertRaisesRegex(ValueError, "pedido não foi truncado"):
            pipeline._fit_prompt("Escreva um HTML simples.", oversized_task)
        prompt, fit = pipeline._fit_prompt(
            "Escreva um HTML simples.",
            "Crie uma cena curta com cores e movimento.",
            reserve_tokens=64,
        )
        self.assertIn("Crie uma cena curta com cores e movimento.", prompt)
        self.assertFalse(fit["user_prompt_truncated"])
        self.assertLessEqual(fit["prompt_tokens"] + 64, fit["context_limit"])
        self.assertEqual(fit["available_generation_tokens"], fit["context_limit"] - fit["prompt_tokens"])

    def test_refinement_prompt_includes_previous_output_verbatim_and_never_truncates_it(self):
        pipeline = ApolloStudioPipeline.__new__(ApolloStudioPipeline)
        pipeline.model = FakeModel()
        pipeline.model.config.context = 1024
        previous = "PREVIOUS_OUTPUT_START\n" + ("old-code-fragment " * 24) + "\nPREVIOUS_OUTPUT_END"
        refinement_task = "Revise o jogo e corrija o controle de movimento."
        prompt, fit = pipeline._fit_prompt(
            "Revise o documento HTML completo.",
            refinement_task,
            previous_output=previous,
            source_run_id="run-baseline-001",
        )
        self.assertIn(previous, prompt)
        self.assertTrue(fit["previous_output"]["included"])
        self.assertEqual(fit["previous_output"]["source_run_id"], "run-baseline-001")
        self.assertEqual(fit["previous_output"]["sha256"], __import__("hashlib").sha256(previous.encode()).hexdigest())
        self.assertFalse(fit["user_prompt_truncated"])
        self.assertIn(refinement_task, prompt)
        self.assertLessEqual(fit["prompt_tokens"], fit["context_limit"])

    def test_refinement_fails_explicitly_if_full_previous_output_cannot_fit(self):
        pipeline = ApolloStudioPipeline.__new__(ApolloStudioPipeline)
        pipeline.model = FakeModel()
        previous = "X" * 900
        with self.assertRaisesRegex(ValueError, "texto anterior foi preservado integralmente"):
            pipeline._fit_prompt(
                "Revise.",
                "pedido",
                previous_output=previous,
                source_run_id="baseline-too-large",
            )

    def test_refinement_trace_records_the_exact_previous_role_output(self):
        with tempfile.TemporaryDirectory() as temp:
            pipeline = ApolloStudioPipeline.__new__(ApolloStudioPipeline)
            pipeline.model = FakeModel()
            pipeline.model.config.context = 1024
            pipeline.lock = threading.Lock()
            pipeline.checkpoint = str(pipeline.model.checkpoint_path)
            previous = {
                "programming": "<html>prior game output</html>",
                "image": "<svg>prior cover output</svg>",
                "video": '{"title":"prior ad","scenes":[]}',
            }
            result = pipeline.run(
                "Revise as três entregas.",
                Path(temp),
                previous_outputs=previous,
                source_run_id="baseline-run-42",
            )
            for stage in result["stages"]:
                role = stage["agent"]
                self.assertEqual(stage["previous_output_text"], previous[role])
                self.assertEqual(stage["previous_output_source_run_id"], "baseline-run-42")
                self.assertTrue(stage["prompt_fit"]["previous_output"]["included"])
                self.assertIn(previous[role], stage["prompt"])

    def test_studio_task_loader_accepts_creative_schema_without_language(self):
        import json
        from experimental.studio_training_run import load_studio_tasks
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "studio.jsonl"
            item = {
                "task_id": "studio-loader-test",
                "project": "independent-project",
                "split": "evaluation",
                "origin": "new test prompt",
                "agent": "programming,image,video",
                "prompt": "Crie uma cena 3D e uma capa.",
                "acceptance_criteria": ["HTML", "SVG", "storyboard"],
                "rubric_checks": {"programming": ["webgl"], "image": ["<svg"], "video": ["scenes"]}
            }
            path.write_text(json.dumps(item) + "\n", encoding="utf-8")
            self.assertEqual(load_studio_tasks(path), [item])

    def test_studio_task_loader_rejects_missing_creative_fields(self):
        import json
        from experimental.studio_training_run import load_studio_tasks
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "studio.jsonl"
            path.write_text(json.dumps({"task_id": "incomplete", "project": "p", "split": "evaluation", "prompt": "x"}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Tarefa Studio incompleta"):
                load_studio_tasks(path)

    def test_failed_model_output_is_preserved_in_stage_trace(self):
        class FailingModel(FakeModel):
            def generate(self, prompt, max_new_tokens, temperature):
                self.calls += 1
                self.last_generation = {"tokens_generated": 10, "max_new_tokens": max_new_tokens, "useful_text": False, "raw_output": "texto repetitivo do modelo"}
                raise RuntimeError("NoUsefulResponseError: texto sem utilidade")
        with tempfile.TemporaryDirectory() as temp:
            pipeline = ApolloStudioPipeline.__new__(ApolloStudioPipeline)
            pipeline.model = FailingModel()
            pipeline.lock = threading.Lock()
            pipeline.checkpoint = str(pipeline.model.checkpoint_path)
            result = pipeline.run("Crie o jogo.", Path(temp))
            self.assertEqual(pipeline.model.calls, 3)
            self.assertEqual(result["success_count"], 0)
            for stage in result["stages"]:
                self.assertIn("texto repetitivo", stage["raw_output"])
                self.assertEqual(stage["generation"]["useful_text"], False)

    def test_programming_agent_blocks_external_or_dangerous_capabilities(self):
        unsafe = GAME.replace(
            'requestAnimationFrame(loop)',
            "fetch('https://example.invalid');requestAnimationFrame(loop)",
        )
        with self.assertRaisesRegex(ValueError, "capacidade externa"):
            validate_game_html(unsafe)

    def test_svg_is_validated_and_scripts_are_rejected(self):
        self.assertIn("<svg", validate_svg(SVG))
        with self.assertRaisesRegex(ValueError, "Elemento SVG não permitido"):
            validate_svg(SVG.replace("</svg>", "<script>alert(1)</script></svg>"))

    def test_storyboard_contract(self):
        normalized = parse_storyboard(json.dumps(BOARD))
        self.assertEqual(len(normalized["scenes"]), 2)
        with self.assertRaises(ValueError):
            parse_storyboard('{"scenes":[]}')

    def test_ai_pipeline_calls_same_model_for_all_roles_and_saves_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            pipeline = ApolloStudioPipeline.__new__(ApolloStudioPipeline)
            pipeline.model = FakeModel()
            pipeline.lock = threading.Lock()
            pipeline.checkpoint = str(pipeline.model.checkpoint_path)
            events = []
            result = pipeline.run("Flappy Bird 3D, tema espacial.", Path(temp), report=events.append)
            self.assertEqual(pipeline.model.calls, 3)
            for stage in result["stages"]:
                fit = stage["prompt_fit"]
                self.assertLessEqual(fit["prompt_tokens"] + stage["max_new_tokens"], 512)
                self.assertFalse(fit["user_prompt_truncated"])
                self.assertLessEqual(stage["max_new_tokens"], stage["requested_max_new_tokens"])
                self.assertLessEqual(stage["generation"]["tokens_generated"], stage["max_new_tokens"])
                self.assertFalse(stage["generation"]["output_truncated_by_token_budget"])
            self.assertEqual(result["total_stages"], 3)
            self.assertEqual(result["success_count"], 3)
            self.assertEqual(result["stages"][0]["agent"], "programming")
            self.assertEqual(result["stages"][1]["agent"], "image")
            self.assertEqual(result["stages"][2]["agent"], "video")
            self.assertEqual(result["model"]["checkpoint_step"], 12)
            self.assertTrue(Path(result["files"]["game"]).is_file())
            self.assertTrue(Path(result["files"]["cover"]).is_file())
            self.assertTrue(Path(result["files"]["storyboard"]).is_file())
            self.assertTrue(Path(result["files"]["archive"]).is_file())
            trace = json.loads(Path(result["files"]["trace"]).read_text(encoding="utf-8"))
            self.assertEqual(len(trace["stages"]), 3)
            self.assertIn("raw_output", trace["stages"][0])
            self.assertEqual(len(events), len(result["events"]))
            self.assertEqual(result["fixed_content"]["game_source_template"], "nenhum")

    def test_failed_agent_outputs_still_record_attempted_validators(self):
        class MalformedModel(FakeModel):
            def generate(self, prompt, max_new_tokens, temperature):
                self.calls += 1
                self.last_generation = {
                    "tokens_generated": 12,
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature,
                    "checkpoint_step": 12,
                    "useful_text": True,
                    "raw_output": "texto malformado produzido pelo modelo",
                    "generated_token_ids": [90] * 12,
                }
                if "agente de programação" in prompt:
                    output = "texto sem HTML"
                elif "agente visual" in prompt:
                    output = "texto sem SVG"
                else:
                    output = "{storyboard inválido"
                self.last_generation["raw_output"] = output
                return output

        with tempfile.TemporaryDirectory() as temp:
            pipeline = ApolloStudioPipeline.__new__(ApolloStudioPipeline)
            pipeline.model = MalformedModel()
            pipeline.lock = threading.Lock()
            pipeline.checkpoint = str(pipeline.model.checkpoint_path)
            result = pipeline.run("Flappy Bird 3D.", Path(temp))
            stages = {stage["agent"]: stage for stage in result["stages"]}
            self.assertIn("HTML output gate", " ".join(stages["programming"]["tools"]))
            self.assertIn("SVG output gate", " ".join(stages["image"]["tools"]))
            self.assertIn("JSON storyboard parser", " ".join(stages["video"]["tools"]))
            self.assertEqual(result["success_count"], 0)
            for stage in result["stages"]:
                self.assertEqual(len(stage["generation"]["generated_token_ids"]), 12)
                self.assertEqual(stage["raw_output"], stage["generation"]["raw_output"])

    def test_video_tool_renders_model_storyboard_when_tools_exist(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow indisponível")
        import shutil
        if not shutil.which("ffmpeg"):
            self.skipTest("FFmpeg indisponível")
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "ad.mp4"
            info = render_video(BOARD, target)
            self.assertEqual(info["storyboard_authored_by"], "Apollo local checkpoint")
            self.assertEqual(target.read_bytes()[4:8], b"ftyp")
            self.assertGreater(target.stat().st_size, 1024)

    def test_output_path_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            outside = root.parent / (root.name + "-outside.txt")
            outside.write_text("x", encoding="utf-8")
            try:
                with self.assertRaises((FileNotFoundError, ValueError)):
                    safe_output_file(root, "../" + outside.name)
            finally:
                outside.unlink(missing_ok=True)

class RunManagerTests(unittest.TestCase):
    def test_only_one_shared_model_run_can_be_active(self):
        class BlockingPipeline:
            def __init__(self):
                self.entered = threading.Event()
                self.release = threading.Event()
            def run(self, prompt, output_root, report=None):
                self.entered.set()
                if not self.release.wait(2):
                    raise TimeoutError("test pipeline release timeout")
                return {"status": "completed", "stages": []}

        with tempfile.TemporaryDirectory() as temp:
            pipeline = BlockingPipeline()
            manager = RunManager(pipeline, Path(temp))
            run_id = manager.start("Primeiro pedido")
            self.assertTrue(pipeline.entered.wait(1))
            with self.assertRaisesRegex(ValueError, "execução Apollo em andamento"):
                manager.start("Segundo pedido")
            pipeline.release.set()
            deadline = time.monotonic() + 1
            while manager.active_run_id is not None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertIsNone(manager.active_run_id)
            self.assertEqual(manager.get(run_id)["result"]["status"], "completed")


class StudioServerTests(unittest.TestCase):
    def test_local_http_run_surfaces_agent_artifacts_without_executing_game(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pipeline = ApolloStudioPipeline.__new__(ApolloStudioPipeline)
            pipeline.model = FakeModel()
            pipeline.lock = threading.Lock()
            pipeline.checkpoint = str(pipeline.model.checkpoint_path)
            output_root = root / "outputs"
            manager = RunManager(pipeline, output_root)
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                make_handler(output_root, pipeline=pipeline, manager=manager),
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                request = urllib.request.Request(
                    base + "/api/runs",
                    data=json.dumps({"prompt": "Flappy Bird 3D com tema espacial"}).encode(),
                    headers={"Content-Type": "application/json", "Origin": base, "Sec-Fetch-Site": "same-origin", "X-Apollo-Studio-Request": "same-origin"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=2) as response:
                    self.assertEqual(response.status, 202)
                    run_id = json.loads(response.read())["run_id"]

                deadline = time.monotonic() + 8
                record = None
                while time.monotonic() < deadline:
                    with urllib.request.urlopen(base + "/api/runs/" + run_id, timeout=2) as response:
                        record = json.loads(response.read())
                    if record.get("result") or record.get("error"):
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(record)
                self.assertIsNotNone(record.get("result"))
                result = record["result"]
                self.assertEqual(len(result["stages"]), 3)
                self.assertTrue(result["stages"][0]["artifact_url"])
                self.assertTrue(result["stages"][1]["artifact_url"])
                self.assertTrue(result["stages"][0]["artifact_url"].startswith("/output/" + result["run_id"] + "/"))
                self.assertTrue(result["stages"][1]["artifact_url"].startswith("/output/" + result["run_id"] + "/"))
                with urllib.request.urlopen(base + result["stages"][0]["artifact_url"], timeout=2) as response:
                    self.assertIn("attachment", response.headers.get("Content-Disposition", ""))
                    self.assertIn(b"<canvas", response.read())
                with urllib.request.urlopen(base + result["stages"][1]["artifact_url"], timeout=2) as response:
                    self.assertIn(b"<svg", response.read()[:300])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)

    def test_server_rejects_cross_site_generation_before_dispatch(self):
        class NoCallManager:
            def __init__(self):
                self.called = False
            def start(self, prompt):
                self.called = True
                raise AssertionError("cross-origin request reached the run manager")

        with tempfile.TemporaryDirectory() as temp:
            manager = NoCallManager()
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                make_handler(Path(temp), pipeline=object(), manager=manager),
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                malicious = urllib.request.Request(
                    base + "/api/runs",
                    data=json.dumps({"prompt": "Generate"}).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Origin": "https://other-site.invalid",
                        "Sec-Fetch-Site": "cross-site",
                        "X-Apollo-Studio-Request": "same-origin",
                    },
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(malicious)
                self.assertEqual(error.exception.code, 403)
                self.assertFalse(manager.called)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)

    def test_server_refuses_generation_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Path(temp)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(base + "/api/health") as response:
                    health = json.loads(response.read())
                self.assertTrue(health["local_only"])
                self.assertTrue(health["checkpoint_required"])
                request = urllib.request.Request(
                    base + "/api/runs",
                    data=json.dumps({"prompt": "Crie um jogo"}).encode(),
                    headers={"Content-Type": "application/json", "Origin": base, "Sec-Fetch-Site": "same-origin", "X-Apollo-Studio-Request": "same-origin"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(request)
                self.assertEqual(error.exception.code, 409)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=3)

if __name__ == "__main__":
    unittest.main()
