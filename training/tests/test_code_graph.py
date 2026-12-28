import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

from apollo.cli import ApolloShell

from apollo.code_graph import (
    build_graph, impact_analysis, load_graph, locate_files, query_graph,
    save_graph, task_context, ensure_graph_current, GraphStaleError,
)
from apollo.team import AgentCatalog


class CodeGraphTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        package = self.root / "src" / "apollo"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        (package / "core.py").write_text(
            "class Engine:\n"
            "    def start(self):\n"
            "        return self.validate()\n"
            "    def validate(self):\n"
            "        return True\n"
            "def render():\n"
            "    return 'ok'\n",
            encoding="utf-8",
        )
        (package / "cli.py").write_text(
            "from apollo.core import Engine\n"
            "class App:\n"
            "    def run(self):\n"
            "        return self.load()\n"
            "    def load(self):\n"
            "        return Engine().start()\n"
            "def entry():\n"
            "    return render()\n",
            encoding="utf-8",
        )
        (package / "not_executed.py").write_text(
            "raise RuntimeError('AST scanner imported project source')\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_extracts_imports_definitions_and_self_calls_without_execution(self):
        graph = build_graph(self.root)
        relations = {(e["relation"], e["status"]) for e in graph["edges"]}
        self.assertIn(("imports", "EXTRACTED"), relations)
        self.assertIn(("imports_symbol", "EXTRACTED"), relations)
        self.assertIn(("calls", "EXTRACTED"), relations)
        self.assertTrue(any(n.get("name") == "Engine" for n in graph["nodes"]))
        self.assertEqual(graph["file_count"], 4)

    def test_name_based_calls_and_inheritance_are_inferred(self):
        graph = build_graph(self.root)
        self.assertTrue(any(e["relation"] == "possible_call" and e["status"] == "INFERRED"
                            for e in graph["edges"]))
        (self.root / "src" / "apollo" / "derived.py").write_text(
            "from .core import Engine\nclass Special(Engine):\n    pass\n",
            encoding="utf-8",
        )
        graph = build_graph(self.root)
        self.assertTrue(any(e["relation"] == "declares_base" and e["status"] == "EXTRACTED"
                            for e in graph["edges"]))
        self.assertTrue(any(e["relation"] == "possible_inheritance" and e["status"] == "INFERRED"
                            for e in graph["edges"]))

    def test_query_locate_and_impact_separate_evidence(self):
        graph = build_graph(self.root)
        result = query_graph(graph, "Engine")
        self.assertTrue(result["matches"])
        self.assertIn("src/apollo/core.py", locate_files(graph, "Engine"))
        impact = impact_analysis(graph, "src/apollo/core.py")
        self.assertTrue(impact["found"])
        self.assertTrue(any(e["relation"] == "imports" for e in impact["extracted"]))

    def test_map_context_reaches_plans_and_tasks_and_no_map_is_explicit(self):
        graph = build_graph(self.root)
        without = task_context(None, "update command planning")
        with_map = task_context(graph, "update command planning")
        self.assertIn("Grafo local indisponível", without)
        self.assertIn("Grafo AST local", with_map)
        self.assertNotEqual(without, with_map)

        catalog = AgentCatalog(self.root / "apollo-state")
        plan_without = catalog.draft_plan(
            "Atualizar o planejamento da CLI", code_graph_context=without
        )
        plan_with = catalog.draft_plan(
            "Atualizar o planejamento da CLI", code_graph_context=with_map
        )
        self.assertIn("Grafo local indisponível", plan_without["code_graph_context"])
        self.assertIn("Grafo AST local", plan_with["code_graph_context"])
        tasks = catalog.approve_plan(plan_with["id"])
        self.assertTrue(tasks)
        self.assertTrue(all(task["code_graph_context"] == with_map[:2400] for task in tasks))

    def test_actual_apollo_repository_map_finds_plan_dependency(self):
        project_root = Path(__file__).resolve().parents[2]
        graph = build_graph(project_root)
        self.assertGreater(graph["file_count"], 10)
        self.assertIn("training/apollo/team.py", locate_files(graph, "draft_plan"))
        self.assertTrue(any(
            edge["relation"] == "imports"
            and edge["source"] == "file:training/apollo/cli.py"
            and edge["target"] == "file:training/apollo/team.py"
            and edge["status"] == "EXTRACTED"
            for edge in graph["edges"]
        ))

        task = "draft_plan code_graph_context"
        without_map = task_context(None, task)
        with_map = task_context(graph, task)
        self.assertNotEqual(without_map, with_map)
        self.assertIn("Grafo AST local", with_map)

    def test_real_cli_graph_command_maps_locates_and_refreshes(self):
        shell = object.__new__(ApolloShell)
        shell.jobs = SimpleNamespace(directory=self.root / "apollo-home")
        shell.config = {}
        with patch("apollo.cli.save_config"):
            shell.graph_command(["map", str(self.root)])
        self.assertIsNotNone(shell._load_code_graph())
        self.assertIn("Grafo AST local", shell._code_graph_context("Engine"))
        output = StringIO()
        with redirect_stdout(output):
            shell.command("/graph locate Engine")
        self.assertIn("src/apollo/core.py", output.getvalue())

        before = shell._load_code_graph()["project_fingerprint"]
        (self.root / "src" / "apollo" / "new_cli.py").write_text(
            "def command_entry():\n    return 1\n", encoding="utf-8"
        )
        self.assertIn("Mapa desatualizado", shell._code_graph_context("Engine"))
        with self.assertRaises(GraphStaleError):
            shell._load_code_graph()
        with patch("apollo.cli.save_config"):
            shell.command("/graph update")
        after = shell._load_code_graph()["project_fingerprint"]
        self.assertNotEqual(before, after)

    def test_main_chat_prompt_receives_graph_context(self):
        shell = object.__new__(ApolloShell)
        shell.inference = Mock()
        shell.inference.generate.return_value = "42"
        shell.config = {"memory_recall_enabled": False}
        shell.team = SimpleNamespace(
            snapshot=lambda: {"registered_agents": 0, "queued_tasks": 0},
            state={"tasks": []},
        )
        shell.chat_history = []
        shell.last_failed_chat = None
        shell.recent_agent_runs = lambda: []
        shell._code_graph_context = lambda task: "Grafo AST local: file:training/apollo/cli.py"
        profile = {
            "assistant_name": "Apollo",
            "tone": "natural, claro e direto em português brasileiro",
            "user_call_name": "",
            "custom_instructions": "",
        }
        with patch("apollo.cli.get_profile", return_value=profile):
            shell.chat("Localize draft_plan")
        prompt = shell.inference.generate.call_args.args[0]
        self.assertIn("Grafo AST local", prompt["code_graph"])

    def test_programming_agent_receives_graph_context(self):
        shell = object.__new__(ApolloShell)
        shell.inference = object()
        shell.team = SimpleNamespace(
            snapshot=lambda: {"registered_agents": 0, "queued_tasks": 0},
            state={"tasks": []},
        )
        shell._code_graph_context = lambda task: "Grafo AST local: symbol:team.py::draft_plan"
        result = {
            "task_id": "task-1",
            "status": "awaiting_review_and_isolated_validation",
            "artifact": "proposal.md",
        }
        with patch("apollo.cli.ProgrammingAgent") as agent_class:
            agent_class.return_value.run.return_value = result
            shell.run_agent(["run", "programming", "Localize draft_plan"])
        summary = agent_class.return_value.run.call_args.args[1]
        graph_context = agent_class.return_value.run.call_args.kwargs["code_graph_context"]
        self.assertNotIn("Grafo AST local", summary)
        self.assertIn("Grafo AST local", graph_context)

    def test_persistence_and_fingerprint_refresh_when_project_changes(self):
        graph = build_graph(self.root)
        path = save_graph(graph, self.root / "state" / "graph.json")
        loaded = load_graph(path)
        self.assertEqual(graph["project_fingerprint"], loaded["project_fingerprint"])
        (self.root / "src" / "apollo" / "new_module.py").write_text(
            "def new_symbol():\n    return 1\n", encoding="utf-8")
        updated = build_graph(self.root)
        self.assertNotEqual(graph["project_fingerprint"], updated["project_fingerprint"])
        save_graph(updated, path)
        self.assertEqual(updated["project_fingerprint"], load_graph(path)["project_fingerprint"])

    def test_symbolic_linked_source_is_skipped(self):
        external = self.root / "outside.py"
        external.write_text("def should_not_enter_graph(): pass\n", encoding="utf-8")
        link = self.root / "src" / "apollo" / "linked.py"
        try:
            link.symlink_to(external)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are unavailable on this platform")
        graph = build_graph(self.root)
        self.assertFalse(any(n.get("path") == "src/apollo/linked.py" for n in graph["nodes"]))
        self.assertTrue(any("symlink" in warning for warning in graph["warnings"]))



    def test_from_dot_import_resolves_child_module(self):
        package = self.root / "src" / "apollo"
        (package / "helper.py").write_text("def helper():\n    return 7\n", encoding="utf-8")
        (package / "cli.py").write_text(
            "from . import helper\n\ndef main():\n    return helper.helper()\n",
            encoding="utf-8",
        )
        graph = build_graph(self.root)
        self.assertTrue(any(
            edge["source"] == "file:src/apollo/cli.py"
            and edge["target"] == "file:src/apollo/helper.py"
            and edge["relation"] == "imports_submodule"
            and edge["status"] == "INFERRED"
            and edge["confidence"] == "low"
            for edge in graph["edges"]
        ))
        self.assertTrue(any(
            edge["source"] == "file:src/apollo/cli.py"
            and edge["target"] == "file:src/apollo/__init__.py"
            and edge["relation"] == "imports"
            and edge["status"] == "EXTRACTED"
            for edge in graph["edges"]
        ))

    def test_impact_analysis_flags_ambiguous_basename(self):
        other = self.root / "src" / "other"
        other.mkdir(parents=True)
        (other / "core.py").write_text("def another():\n    return False\n", encoding="utf-8")
        graph = build_graph(self.root)
        ambiguous = impact_analysis(graph, "core.py")
        self.assertTrue(ambiguous["found"])
        self.assertTrue(ambiguous["ambiguous"])
        self.assertEqual(set(ambiguous["matched_paths"]),
                         {"src/apollo/core.py", "src/other/core.py"})
        self.assertEqual(ambiguous["extracted"], [])
        exact = impact_analysis(graph, "src/apollo/core.py")
        self.assertTrue(exact["found"])
        self.assertFalse(exact["ambiguous"])
        self.assertEqual(exact["matched_paths"], ["src/apollo/core.py"])

    def test_saved_graph_rejected_when_source_changes(self):
        graph = build_graph(self.root)
        ensure_graph_current(graph, self.root)
        (self.root / "src" / "apollo" / "core.py").write_text(
            "class Engine:\n    def changed(self):\n        return False\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(GraphStaleError, "fingerprint"):
            ensure_graph_current(graph, self.root)

if __name__ == "__main__":
    unittest.main()
