import asyncio,unittest
from apollo.orchestrator import AgentOrchestrator,AgentTask,ApprovalGate
class OrchestratorTests(unittest.IsolatedAsyncioTestCase):
 async def test_progress_and_results_return_to_orchestrator(self):
  async def runner(task,report): report("metade"); return {"answer":task.input["q"]}
  tasks=[AgentTask("1","reviewer",{"q":"ok"}),AgentTask("2","tester",{"q":"pass"})]
  result=await AgentOrchestrator(2).run(tasks,runner)
  self.assertEqual([x.status for x in result],["completed","completed"]);self.assertEqual(result[0].result,{"answer":"ok"});self.assertTrue(any(x["message"]=="metade" for x in result[0].events))
 async def test_worker_limit_validation(self):
  with self.assertRaises(ValueError): AgentOrchestrator(21)
 def test_protected_action_needs_one_time_approval(self):
  gate=ApprovalGate()
  with self.assertRaises(PermissionError): gate.require("run_command","approval-1")
  gate.approve("approval-1");gate.require("run_command","approval-1")
  with self.assertRaises(PermissionError): gate.require("run_command","approval-1")
if __name__=="__main__":unittest.main()
