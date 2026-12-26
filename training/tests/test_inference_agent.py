import json
import tempfile
import unittest
from pathlib import Path

import torch

from apollo.agent_runtime import ProgrammingAgent
from apollo.inference import ApolloInference
from apollo.model import ApolloConfig, ApolloLM
from apollo.tokenizer import ByteBPETokenizer
from evaluate_code_tasks import inspect_python_syntax, load_tasks


class InferenceAndProgrammingAgentTests(unittest.TestCase):
    def _checkpoint(self, folder):
        text = "def soma(a, b):\n    return a + b\n" * 10
        tokenizer = ByteBPETokenizer.train([text], vocab_size=260)
        config = ApolloConfig(vocab_size=tokenizer.vocab_size, context=16, width=8, layers=1, heads=2, dropout=0.0)
        torch.manual_seed(13)
        model = ApolloLM(config)
        checkpoint = folder / "checkpoint.pt"
        torch.save({"step": 1, "config": config.to_dict(), "model": model.state_dict()}, checkpoint)
        tokenizer.save(folder / "tokenizer.json")
        return checkpoint

    def test_local_checkpoint_generates_and_programming_agent_persists_proposal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = self._checkpoint(root)
            model = ApolloInference(checkpoint, gpu_mode="one", gpu_index=999)
            response = model.generate("Complete a função soma:", max_new_tokens=12, temperature=0)
            self.assertIsInstance(response, str)
            self.assertGreater(model.last_generation["tokens_generated"], 0)
            self.assertEqual(model.device.type, "cpu")
            agent = ProgrammingAgent(model, home=root / "apollo-home")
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

    def test_python_syntax_inspection_does_not_execute_candidate(self):
        fence = chr(96) * 3
        good = inspect_python_syntax(f"{fence}python\ndef soma(a, b):\n    return a + b\n{fence}")
        bad = inspect_python_syntax(f"{fence}python\ndef soma(:\n    pass\n{fence}")
        missing = inspect_python_syntax("Não há bloco de código.")
        self.assertEqual(good, {"status": "parsed", "syntax_ok": True})
        self.assertFalse(bad["syntax_ok"])
        self.assertEqual(missing["status"], "no_python_block")

    def test_code_evaluation_tasks_are_marked_as_separate_holdout(self):
        task_path = Path(__file__).resolve().parents[1] / "evaluation" / "code_tasks.jsonl"
        task_items = load_tasks(task_path)
        self.assertGreaterEqual(len(task_items), 5)
        self.assertEqual({item["project"] for item in task_items}, {"apollo-code-evaluation-v1"})
        self.assertTrue(all(item["split"] == "evaluation" for item in task_items))


    def test_cli_routes_chat_and_programming_agent_through_shared_loaded_model(self):
        import os
        from unittest.mock import patch
        from apollo.cli import ApolloShell

        class FakeModel:
            checkpoint_path = Path("/tmp/fake-apollo-checkpoint.pt")
            checkpoint_step = 12
            last_generation = {"tokens_generated": 8}
            def __init__(self):
                self.prompts = []
            def generate(self, prompt, max_new_tokens=96, temperature=0.0):
                self.prompts.append(prompt)
                return "def proposta():\\n    return 42"

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"APOLLO_HOME": temp}):
            shell = ApolloShell(color=False)
            fake = FakeModel()
            shell.inference = fake
            shell.command("/chat Mostre o andamento da equipe.")
            shell.command('/agent run programming "Crie uma função Python simples."')
            self.assertEqual(len(fake.prompts), 2)
            self.assertIn("ESTADO DA EQUIPE", fake.prompts[0])
            self.assertTrue((Path(temp) / "agent_runs").is_dir())
            runs = list((Path(temp) / "agent_runs").glob("*/run.json"))
            self.assertEqual(len(runs), 1)
            metadata = json.loads(runs[0].read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "awaiting_review_and_isolated_validation")
            self.assertEqual(metadata["execution"], "not_run_no_verified_sandbox")


if __name__ == "__main__":
    unittest.main()
