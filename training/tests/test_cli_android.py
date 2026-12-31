import contextlib
import io
import os
import tempfile
import unittest
from unittest.mock import patch

from apollo.cli import ApolloShell


class AndroidCliTests(unittest.TestCase):
    def test_profile_plan_and_team_state_survive_shell_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, {"APOLLO_HOME": temp}):
                shell = ApolloShell(color=False)
                shell.command("/profile name Luma")
                shell.command("/profile calls Thur")
                shell.command("/profile tone informal com gírias")
                shell.command("/profile instructions Explique em português")
                shell.command("/agents 100")
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    shell.command("/plan draft Criar um robô 3D")
                self.assertIn("Roteamento por regras simples", output.getvalue())
                plan = shell.team.state["plans"][-1]
                self.assertEqual(plan["status"], "pending_user_approval")
                with contextlib.redirect_stdout(io.StringIO()):
                    shell.command("/plan approve " + plan["id"])
                reopened = ApolloShell(color=False)
                self.assertEqual(reopened.config["profile"]["assistant_name"], "Luma")
                self.assertEqual(reopened.config["profile"]["user_call_name"], "Thur")
                self.assertEqual(reopened.team.snapshot()["concurrency_limit"], 100)
                self.assertEqual(reopened.team.snapshot()["queued_tasks"], len(plan["tasks"]))
                self.assertEqual(reopened.team.snapshot()["functional_ai_agents"], 0)
                with contextlib.redirect_stdout(io.StringIO()):
                    reopened.command("/agent add programming KotlinReviewer --instructions revisar apenas Kotlin")
                self.assertEqual(reopened.team.state["agents"][-1]["instructions"], "revisar apenas Kotlin")

    def test_setup_defaults_to_termux_when_detected(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ,
            {"APOLLO_HOME": temp, "PREFIX": "/data/data/com.termux/files/usr", "TERMUX_VERSION": "0.118"},
        ), patch("builtins.input", side_effect=["", "s"]):
            shell = ApolloShell(color=False)
            with contextlib.redirect_stdout(io.StringIO()):
                shell.setup()
            from apollo.runtime import load_config
            self.assertEqual(load_config()["runtime_mode"], "termux")


    def test_gpu_preference_is_saved_and_visible_without_loading_a_model(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"APOLLO_HOME": temp}):
            shell = ApolloShell(color=False)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                shell.command("/gpu two")
            self.assertEqual(shell.config["gpu_mode"], "two")
            reopened = ApolloShell(color=False)
            self.assertEqual(reopened.config["gpu_mode"], "two")
            self.assertIn("GPUs compatíveis detectadas", output.getvalue())
            self.assertIn("A CLI Android ainda não tem LLM", output.getvalue())

    def test_gpu_index_is_saved_for_one_and_two_modes_without_pytorch(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ, {"APOLLO_HOME": temp}
        ), patch("apollo.cli.optional_torch", return_value=None), patch(
            "apollo.devices.optional_torch", return_value=None
        ):
            shell = ApolloShell(color=False)
            one_output = io.StringIO()
            with contextlib.redirect_stdout(one_output):
                shell.command("/gpu one 1")
            self.assertEqual(shell.config["gpu_mode"], "one")
            self.assertEqual(shell.config["gpu_index"], 1)
            self.assertIn("índice principal solicitado: 1", one_output.getvalue())

            two_output = io.StringIO()
            with contextlib.redirect_stdout(two_output):
                shell.command("/gpu two 1")
            reopened = ApolloShell(color=False)
            self.assertEqual(reopened.config["gpu_mode"], "two")
            self.assertEqual(reopened.config["gpu_index"], 1)
            self.assertIn("Modo duas GPUs solicitado", two_output.getvalue())
            self.assertIn("usando CPU", two_output.getvalue())

            status_output = io.StringIO()
            with contextlib.redirect_stdout(status_output):
                reopened.command("/gpu status")
            self.assertIn("Preferência GPU: two", status_output.getvalue())


    def test_memory_is_explicit_and_only_saved_items_are_retrieved_in_chat(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"APOLLO_HOME": temp}):
            shell = ApolloShell(color=False)
            with contextlib.redirect_stdout(io.StringIO()):
                shell.command('/memory add "A Apollo deve explicar hipóteses e limites."')

            class RecordingModel:
                def generate(self, prompt, **_kwargs):
                    self.prompt = prompt
                    return "Resposta sintética para o teste."

            model = RecordingModel()
            shell.inference = model
            with contextlib.redirect_stdout(io.StringIO()):
                shell.chat("Qual regra da Apollo sobre limites?")
            self.assertEqual(model.prompt["saved_memory"], ["A Apollo deve explicar hipóteses e limites."])
            self.assertEqual(len(shell.memory.list()), 1)  # chat itself added nothing

            with contextlib.redirect_stdout(io.StringIO()):
                shell.command("/memory off")
                shell.chat("Qual regra da Apollo sobre limites?")
            self.assertNotIn("saved_memory", model.prompt)
            self.assertEqual(len(shell.memory.list()), 1)

    def test_learning_example_cli_requires_explicit_approval_and_allows_delete(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"APOLLO_HOME": temp}):
            shell = ApolloShell(color=False)
            output = io.StringIO()
            command = (
                '/learn add --project apollo-code/cli-fixture --license MIT --author "Autoria própria" '
                '--source "Exemplo escrito para Apollo" '
                '--text "def soma(a, b): return a + b"'
            )
            with contextlib.redirect_stdout(output):
                shell.command(command)
            item = shell.learning_examples.list()[0]
            self.assertEqual(item["status"], "pending_review")
            self.assertIn("ainda não faz parte do dataset", output.getvalue())

            with patch("builtins.input", return_value="s"), contextlib.redirect_stdout(io.StringIO()):
                shell.command("/learn approve " + item["id"])
            self.assertEqual(shell.learning_examples.get(item["id"])["status"], "approved")

            with patch("builtins.input", return_value="s"), contextlib.redirect_stdout(io.StringIO()):
                shell.command("/learn delete " + item["id"])
            self.assertEqual(shell.learning_examples.list(), [])



if __name__ == "__main__":
    unittest.main()
