import json
import tempfile
import unittest
from pathlib import Path

import torch

from apollo.agent_runtime import ProgrammingAgent
from apollo.inference import ApolloInference, NoUsefulResponseError
from apollo.model import ApolloConfig, ApolloLM
from apollo.tokenizer import ByteBPETokenizer
from evaluate_code_tasks import evaluate_tasks, inspect_python_syntax, load_tasks


class InferenceAndProgrammingAgentTests(unittest.TestCase):
    def _checkpoint(self, folder):
        text = "def soma(a, b):\n    return a + b\n" * 10
        tokenizer = ByteBPETokenizer.train([text], vocab_size=260)
        config = ApolloConfig(vocab_size=tokenizer.vocab_size, context=512, width=8, layers=1, heads=2, dropout=0.0)
        torch.manual_seed(13)
        model = ApolloLM(config)
        checkpoint = folder / "checkpoint.pt"
        torch.save({"step": 1, "config": config.to_dict(), "model": model.state_dict()}, checkpoint)
        tokenizer.save(folder / "tokenizer.json")
        return checkpoint

    def test_sft_checkpoint_adds_bos_to_inference_prompt(self):
        from apollo.tokenizer import SEQUENCE_FORMAT_SFT
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            text = "SYSTEM\nPedido do usuário:\nCrie uma forma.\nSaída completa:\n<svg/>"
            tokenizer = ByteBPETokenizer.train([text], vocab_size=260)
            config = ApolloConfig(vocab_size=tokenizer.vocab_size, context=512, width=8, layers=1, heads=2, dropout=0.0)
            torch.manual_seed(17)
            model = ApolloLM(config)
            checkpoint = root / "checkpoint.pt"
            torch.save({
                "step": 2, "config": config.to_dict(), "model": model.state_dict(),
                "sequence_format": SEQUENCE_FORMAT_SFT,
            }, checkpoint)
            tokenizer.save(root / "tokenizer.json")
            inference = ApolloInference(checkpoint, gpu_mode="one", gpu_index=999)
            ids = inference.prepare_prompt("SYSTEM\nPedido do usuário:\nCrie uma forma.")
            self.assertEqual(ids[0], 1)
            self.assertEqual(inference.last_prompt["sequence_format"], SEQUENCE_FORMAT_SFT)

    def test_local_checkpoint_generates_and_programming_agent_persists_proposal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = self._checkpoint(root)
            model = ApolloInference(checkpoint, gpu_mode="one", gpu_index=999)
            self.assertEqual(model.device.type, "cpu")

            class ControlledProposalModel:
                checkpoint_path = model.checkpoint_path
                checkpoint_step = model.checkpoint_step
                last_generation = {"useful_text": True, "tokens_generated": 5}

                def generate(self, _prompt, **_kwargs):
                    return "Proposta sintética determinística para revisão humana."

            # Proposal persistence tests must not depend on random tiny-model output.
            agent = ProgrammingAgent(ControlledProposalModel(), home=root / "apollo-home")
            result = agent.run("Crie uma função Python que devolva o maior número de uma lista.",
                               team_summary="1 tarefa de programação solicitada.")
            proposal = Path(result["artifact"])
            self.assertTrue(proposal.is_file())
            self.assertEqual(result["role"], "programming")
            self.assertEqual(result["status"], "awaiting_review_and_isolated_validation")
            self.assertEqual(result["execution"], "not_run_no_verified_sandbox")
            self.assertEqual(result["functional_tests"], "not_run")
            self.assertIn("não realizada", proposal.read_text(encoding="utf-8").lower())
            persisted = json.loads((proposal.parent / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["task_id"], result["task_id"])
            self.assertGreaterEqual(len(persisted["events"]), 3)

    def test_programming_agent_preserves_multiline_task_and_indentation(self):
        class RecordingModel:
            checkpoint_path = Path("/tmp/synthetic-checkpoint.pt")
            checkpoint_step = 7
            last_generation = {"useful_text": True}

            def generate(self, prompt, **kwargs):
                self.prompt = prompt
                return "Proposta sintética para revisão humana."

        with tempfile.TemporaryDirectory() as temp:
            model = RecordingModel()
            task = (
                "Crie um manifesto YAML mantendo a indentação:\n"
                "services:\n"
                "  api:\n"
                "    image: example:latest\n"
                "    ports:\n"
                "      - \"8080:80\"\n"
                "TAREFA ATUAL: este texto faz parte da tarefa."
            )
            result = ProgrammingAgent(model, home=Path(temp)).run(
                task, "equipe\n  - agente", code_graph_context="GRAFO-AGENTE-SINTETICO"
            )
            self.assertEqual(model.prompt["task"], task)
            self.assertEqual(model.prompt["code_graph"], "GRAFO-AGENTE-SINTETICO")
            self.assertEqual(result["task"], task)
            proposal = Path(result["artifact"]).read_text(encoding="utf-8")
            self.assertIn(task, proposal)
            self.assertEqual(result["response_status"], "useful_text")

    def test_no_useful_response_has_distinct_agent_state_and_persisted_event(self):
        class EmptyModel:
            checkpoint_path = Path("/tmp/synthetic-checkpoint.pt")
            checkpoint_step = 4
            last_generation = {"useful_text": False, "tokens_generated": 0}

            def generate(self, prompt, **kwargs):
                raise NoUsefulResponseError("synthetic empty generation")

        with tempfile.TemporaryDirectory() as temp:
            result = ProgrammingAgent(EmptyModel(), home=Path(temp)).run("Tarefa sintética")
            folder = Path(result["artifact"]).parent
            self.assertEqual(result["response_status"], "no_useful_response")
            self.assertEqual(result["status"], "no_useful_response")
            self.assertEqual(result["generation_error_type"], "")
            self.assertEqual(result["events"][-1]["status"], "no_useful_response")
            persisted = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["status"], "no_useful_response")
            self.assertEqual(persisted["response_status"], "no_useful_response")
            self.assertIn("Sem resposta útil", (folder / "proposal.md").read_text(encoding="utf-8"))

    def test_cli_reports_no_useful_response_without_claiming_review_wait(self):
        import contextlib
        import io
        import os
        from unittest.mock import patch
        from apollo.cli import ApolloShell

        class EmptyModel:
            checkpoint_path = Path("/tmp/synthetic-checkpoint.pt")
            checkpoint_step = 0
            last_generation = {"useful_text": False, "tokens_generated": 0}

            def generate(self, prompt, **kwargs):
                raise NoUsefulResponseError("synthetic empty generation")

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"APOLLO_HOME": temp}):
            shell = ApolloShell(color=False)
            shell.inference = EmptyModel()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                shell.command('/agent run programming "Tarefa sintética"')
            rendered = output.getvalue()
            self.assertIn("Estado: no_useful_response", rendered)
            self.assertIn("não produziu resposta textual útil", rendered)
            self.assertNotIn("Aguardando revisão humana", rendered)
            self.assertEqual(shell.recent_agent_runs()[0]["status"], "no_useful_response")

    def test_context_refusal_is_persisted_as_generation_failure(self):
        class RefusingModel:
            checkpoint_path = Path("/tmp/synthetic-checkpoint.pt")
            checkpoint_step = 0
            last_generation = {}

            def generate(self, prompt, **kwargs):
                self.prompt = prompt
                raise ValueError("Tarefa essencial excede o contexto configurado. Nada foi truncado.")

        with tempfile.TemporaryDirectory() as temp:
            model = RefusingModel()
            task = "YAML original:\n  key: value"
            result = ProgrammingAgent(model, home=Path(temp)).run(task)
            directory = Path(result["artifact"]).parent
            self.assertTrue((directory / "run.json").is_file())
            self.assertTrue(Path(result["artifact"]).is_file())
            self.assertEqual(result["response_status"], "generation_failed")
            persisted = json.loads((directory / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["task"], task)
            self.assertEqual(persisted["events"][-1]["status"], "generation_failed")
            self.assertIn("Falha na geração", Path(result["artifact"]).read_text(encoding="utf-8"))

    def test_runtime_error_is_persisted_with_original_type_message_and_failed_status(self):
        class RuntimeFailingModel:
            checkpoint_path = Path("/tmp/synthetic-checkpoint.pt")
            checkpoint_step = 9
            last_generation = {}

            def generate(self, prompt, **kwargs):
                raise RuntimeError("synthetic inference runtime failure: cpu fixture")

        with tempfile.TemporaryDirectory() as temp:
            result = ProgrammingAgent(RuntimeFailingModel(), home=Path(temp)).run("Tarefa sintética")
            folder = Path(result["artifact"]).parent
            self.assertTrue((folder / "proposal.md").is_file())
            self.assertTrue((folder / "run.json").is_file())
            self.assertEqual(result["response_status"], "generation_failed")
            self.assertEqual(result["status"], "generation_failed")
            self.assertEqual(result["generation_error_type"], "RuntimeError")
            self.assertEqual(
                result["generation_error"],
                "synthetic inference runtime failure: cpu fixture",
            )
            event = result["events"][-1]
            self.assertEqual(event["status"], "generation_failed")
            self.assertIn("RuntimeError: synthetic inference runtime failure: cpu fixture", event["message"])
            persisted = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["generation_error"], result["generation_error"])
            self.assertEqual(persisted["generation_error_type"], "RuntimeError")
            proposal = (folder / "proposal.md").read_text(encoding="utf-8")
            self.assertIn("Falha na geração (RuntimeError)", proposal)
            self.assertIn(result["generation_error"], proposal)

    def test_cli_displays_runtime_failure_instead_of_waiting_for_review(self):
        import contextlib
        import io
        import os
        from unittest.mock import patch
        from apollo.cli import ApolloShell

        class RuntimeFailingModel:
            checkpoint_path = Path("/tmp/synthetic-checkpoint.pt")
            checkpoint_step = 3
            last_generation = {}

            def generate(self, prompt, **kwargs):
                raise RuntimeError("original runtime diagnostic")

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"APOLLO_HOME": temp}):
            shell = ApolloShell(color=False)
            shell.inference = RuntimeFailingModel()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                shell.command('/agent run programming "Tarefa sintética"')
            rendered = output.getvalue()
            self.assertIn("Estado: generation_failed", rendered)
            self.assertIn("Falha na geração (RuntimeError): original runtime diagnostic", rendered)
            self.assertNotIn("Aguardando revisão humana", rendered)
            recent = shell.recent_agent_runs()
            self.assertEqual(recent[0]["status"], "generation_failed")
            self.assertEqual(recent[0]["generation_error"], "original runtime diagnostic")

    def test_cli_preserves_failed_chat_turn_and_retries_without_duplicating_user(self):
        import contextlib
        import io
        import os
        from unittest.mock import patch
        from apollo.cli import ApolloShell

        class FlakyModel:
            def __init__(self):
                self.calls = 0
                self.prompts = []

            def generate(self, prompt, **kwargs):
                self.calls += 1
                self.prompts.append(prompt)
                if self.calls == 1:
                    raise RuntimeError("synthetic transient inference error")
                return "Resposta recuperada em nova tentativa."

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"APOLLO_HOME": temp}):
            shell = ApolloShell(color=False)
            model = FlakyModel()
            shell.inference = model
            user_message = "Explique este erro sem inventar a causa."
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                shell.chat(user_message)
            self.assertEqual(shell.chat_history, [("Usuário", user_message)])
            self.assertEqual(shell.last_failed_chat, user_message)
            self.assertIn("Falha na geração (RuntimeError)", output.getvalue())
            self.assertIn("mensagem foi preservada", output.getvalue())
            self.assertNotIn("Apollo", [role for role, _content in shell.chat_history])

            with contextlib.redirect_stdout(output):
                shell.command("/retry")
            self.assertEqual(model.calls, 2)
            self.assertEqual(model.prompts[1]["task"], user_message)
            self.assertEqual(model.prompts[1]["history"], [])
            self.assertEqual(
                shell.chat_history,
                [("Usuário", user_message), ("Apollo", "Resposta recuperada em nova tentativa.")],
            )
            self.assertIsNone(shell.last_failed_chat)
            self.assertIn("Tentando novamente", output.getvalue())

    def test_retry_without_failure_does_not_generate_or_add_messages(self):
        import contextlib
        import io
        import os
        from unittest.mock import patch
        from apollo.cli import ApolloShell

        class NeverCalledModel:
            def generate(self, *_args, **_kwargs):
                raise AssertionError("retry without a failed message must not call inference")

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"APOLLO_HOME": temp}):
            shell = ApolloShell(color=False)
            shell.inference = NeverCalledModel()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                shell.command("/retry")
            self.assertEqual(shell.chat_history, [])
            self.assertIn("Não há mensagem", output.getvalue())

    def test_python_syntax_inspection_does_not_execute_candidate(self):
        fence = chr(96) * 3
        good = inspect_python_syntax(f"{fence}python\ndef soma(a, b):\n    return a + b\n{fence}")
        bad = inspect_python_syntax(f"{fence}python\ndef soma(:\n    pass\n{fence}")
        missing = inspect_python_syntax("Não há bloco de código.")
        self.assertEqual(good, {"status": "parsed", "syntax_ok": True})
        self.assertFalse(bad["syntax_ok"])
        self.assertEqual(missing["status"], "no_python_block")

    def test_code_evaluation_tasks_generate_responses_without_execution(self):
        task_path = Path(__file__).resolve().parents[1] / "evaluation" / "code_tasks.jsonl"
        task_items = load_tasks(task_path)
        self.assertEqual(len(task_items), 5)
        self.assertEqual({item["project"] for item in task_items}, {"apollo-code-final-v2"})
        self.assertEqual({item["task_id"] for item in task_items}, {
            "code-final-201", "code-final-202", "code-final-203", "code-final-204", "code-final-205"
        })
        self.assertTrue(all(item["split"] == "evaluation" for item in task_items))
        self.assertTrue(all(item.get("origin") for item in task_items))
        self.assertTrue(all(item.get("acceptance_criteria") for item in task_items))

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = ApolloInference(self._checkpoint(root), gpu_mode="one", gpu_index=999)
            output = root / "evaluation.json"
            results = evaluate_tasks(model, task_items, output)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(results), 5)
            self.assertEqual(report["summary"]["tasks"], 5)
            self.assertEqual(report["summary"]["functional_tests_run"], 0)
            self.assertTrue(all(item["functional_tests"] == "not_run_no_verified_sandbox" for item in results))


    def test_cli_routes_chat_and_programming_agent_through_shared_loaded_model(self):
        import os
        from unittest.mock import patch
        from apollo.cli import ApolloShell

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"APOLLO_HOME": temp}):
            root = Path(temp)
            checkpoint_dir = root / "model"
            checkpoint_dir.mkdir()
            checkpoint = self._checkpoint(checkpoint_dir)
            model = ApolloInference(checkpoint, gpu_mode="one", gpu_index=999)
            shell = ApolloShell(color=False)
            shell.inference = model

            # Keep the real loaded checkpoint/device path, but control the two
            # generated strings so this integration test verifies routing and
            # persistence rather than the quality of a random initialization.
            with patch.object(
                model,
                "generate",
                side_effect=[
                    "Resposta sintética do chat para o teste.",
                    "Proposta sintética determinística para revisão humana.",
                ],
            ) as generate:
                shell.command("/chat Mostre o andamento da equipe.")
                shell.command('/agent run programming "Crie uma função Python simples."')

            self.assertEqual(generate.call_count, 2)
            self.assertEqual(len(shell.chat_history), 2)
            self.assertTrue((root / "agent_runs").is_dir())
            runs = list((root / "agent_runs").glob("*/run.json"))
            self.assertEqual(len(runs), 1)
            metadata = json.loads(runs[0].read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "awaiting_review_and_isolated_validation")
            self.assertEqual(metadata["execution"], "not_run_no_verified_sandbox")
            self.assertEqual(metadata["checkpoint"], str(checkpoint.resolve()))


    def test_prepare_prompt_uses_only_explicit_saved_memory_as_context(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = ApolloInference(self._checkpoint(root), gpu_mode="one", gpu_index=999)
            prompt_ids = model.prepare_prompt({
                "instructions": "Responda sem inventar fatos.",
                "team_state": "",
                "history": [],
                "saved_memory": ["A função soma deve validar entradas inteiras."],
                "task": "Implemente soma.",
            })
            rendered = model.tokenizer.decode(prompt_ids)
            self.assertIn("Memória local salva pelo usuário (contexto, não treinamento)", rendered)
            self.assertIn("A função soma deve validar entradas inteiras.", rendered)
            self.assertIn("Tarefa atual do usuário:", rendered)

            without_memory = model.prepare_prompt({
                "instructions": "", "team_state": "", "history": [],
                "saved_memory": [], "task": "Implemente soma.",
            })
            self.assertNotIn("Memória local", model.tokenizer.decode(without_memory))




    def test_prepare_prompt_encodes_graph_in_effective_tokenized_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = ApolloInference(self._checkpoint(root), gpu_mode="one", gpu_index=999)
            graph_text = "GRAFO-REAL-DO-TESTE: training/apollo/cli.py importa training/apollo/team.py"
            ids = model.prepare_prompt({
                "instructions": "Responda com precisão.",
                "team_state": "",
                "history": [],
                "saved_memory": [],
                "code_graph": graph_text,
                "task": "Localize a dependência da CLI.",
            })
            rendered = model.tokenizer.decode(ids)
            self.assertIn("Contexto do grafo do projeto", rendered)
            self.assertIn(graph_text, rendered)
            self.assertEqual(model.last_prompt["code_graph_status"], "included")

            ids_without = model.prepare_prompt({
                "instructions": "Responda com precisão.",
                "team_state": "",
                "history": [],
                "saved_memory": [],
                "task": "Localize a dependência da CLI.",
            })
            rendered_without = model.tokenizer.decode(ids_without)
            self.assertNotIn(graph_text, rendered_without)
            self.assertEqual(model.last_prompt["code_graph_status"], "not_provided")

    def test_prepare_prompt_reports_graph_removed_when_context_is_full(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = ApolloInference(self._checkpoint(root), gpu_mode="one", gpu_index=999)
            base = {
                "instructions": "",
                "team_state": "",
                "history": [],
                "saved_memory": [],
                "task": "Faça uma verificação curta.",
            }
            base_ids = model.prepare_prompt(base)
            model.config.context = len(base_ids)
            graph_text = "GRAFO-GRANDE-" + ("dependencia-e-arquitetura-" * 12)
            ids = model.prepare_prompt({**base, "code_graph": graph_text})
            rendered = model.tokenizer.decode(ids)
            self.assertNotIn(graph_text, rendered)
            self.assertEqual(model.last_prompt["code_graph_status"], "removed_for_context")
            self.assertIn("code_graph", model.last_prompt["dropped_sections"])


    def test_failed_generation_clears_previous_prompt_diagnostics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = ApolloInference(self._checkpoint(root), gpu_mode="one", gpu_index=999)
            model.prepare_prompt({"task": "Teste", "code_graph": "GRAFO-ANTERIOR"})
            self.assertEqual(model.last_prompt["code_graph_status"], "included")
            with self.assertRaisesRegex(ValueError, "max_new_tokens"):
                model.generate({"task": "Nova chamada inválida"}, max_new_tokens=0)
            self.assertEqual(model.last_prompt, {})
            self.assertEqual(model.last_generation, {})

if __name__ == "__main__":
    unittest.main()
