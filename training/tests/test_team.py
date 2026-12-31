import tempfile
import unittest
from pathlib import Path
from apollo.team import AgentCatalog, DEFAULT_ROLES, MAX_REGISTERED_AGENTS, suggest_roles
class TeamTests(unittest.TestCase):
    def test_initial_roles_cover_requested_disciplines(self):
        expected = {"chief", "programming", "research", "ideas", "game_design", "testing", "review",
                    "ai_creation", "modeling_3d", "image_creation", "painting", "video_creation", "video_editing"}
        self.assertTrue(expected.issubset(DEFAULT_ROLES))
    def test_custom_role_agent_and_queue_persist(self):
        with tempfile.TemporaryDirectory() as temp:
            team = AgentCatalog(Path(temp))
            team.register_role("shader_art", "Criação de shaders")
            agent = team.register_agent("shader_art", "Material Artist", "Focar em shaders")
            self.assertEqual(agent["enabled_tools"], [])
            reopened = AgentCatalog(Path(temp))
            self.assertEqual(reopened.snapshot()["registered_agents"], 1)
            self.assertEqual(reopened.state["agents"][0]["instructions"], "Focar em shaders")
    def test_limit_200_profiles_and_100_concurrency(self):
        with tempfile.TemporaryDirectory() as temp:
            team = AgentCatalog(Path(temp))
            for index in range(MAX_REGISTERED_AGENTS):
                team.register_agent("programming", f"coder-{index}")
            with self.assertRaisesRegex(ValueError, "200"):
                team.register_agent("programming")
            team.set_concurrency(100)
            self.assertEqual(team.snapshot()["concurrency_limit"], 100)
            with self.assertRaisesRegex(ValueError, "1 e 100"):
                team.set_concurrency(101)
    def test_plan_requires_approval_and_does_not_execute(self):
        with tempfile.TemporaryDirectory() as temp:
            team = AgentCatalog(Path(temp))
            plan = team.draft_plan("Criar um robô 3D")
            self.assertEqual(plan["status"], "pending_user_approval")
            tasks = team.approve_plan(plan["id"])
            self.assertGreater(len(tasks), 1)
            self.assertTrue(all(task["status"] == "queued" for task in tasks))
            self.assertTrue(all(task["executor_state"] == "blocked_no_model_or_safe_executor" for task in tasks))
    def test_router_is_explicitly_rule_based(self):
        self.assertIn("modeling_3d", suggest_roles("Criar um robô 3D"))
        self.assertNotIn("ai_creation", suggest_roles("Criar um robô 3D"))
        self.assertIn("ai_creation", suggest_roles("Criar uma IA de programação"))
    def test_unknown_role_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            team = AgentCatalog(Path(temp))
            with self.assertRaises(ValueError):
                team.draft_plan("Tarefa", ["unknown_role"])
if __name__ == "__main__":
    unittest.main()
