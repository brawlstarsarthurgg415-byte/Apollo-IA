import asyncio
import unittest
from apollo.orchestrator import AgentOrchestrator,AgentTask,ApprovalGate


class OrchestratorTests(unittest.IsolatedAsyncioTestCase):
    async def test_progress_results_and_consolidated_summary(self):
        async def runner(task,report):
            report("metade")
            return {"answer":task.input["q"]}
        tasks=[AgentTask("1","reviewer",{"q":"ok"}),AgentTask("2","tester",{"q":"pass"})]
        orchestrator=AgentOrchestrator(2,max_parallel=2)
        result=await orchestrator.run(tasks,runner)
        self.assertEqual([item.status for item in result],["completed","completed"])
        self.assertEqual(result[0].result,{"answer":"ok"})
        self.assertTrue(any(event["message"]=="metade" for event in result[0].events))
        self.assertEqual(orchestrator.last_summary["completed"],2)

    async def test_worker_limit_validation(self):
        with self.assertRaises(ValueError): AgentOrchestrator(101)
        with self.assertRaisesRegex(ValueError,"Recursos insuficientes"): AgentOrchestrator(10,max_parallel=4)
        self.assertEqual(AgentOrchestrator(100,max_parallel=100).max_agents,100)

    def test_protected_action_requires_exact_one_time_approval(self):
        gate=ApprovalGate(); details={"path":"src/main.py","operation":"read"}
        request_id=gate.request("read_files","src/main.py",details)
        with self.assertRaises(PermissionError): gate.require("read_files","src/main.py",details,request_id)
        gate.approve(request_id)
        with self.assertRaises(PermissionError): gate.require("write_files","src/main.py",details,request_id)
        request_id=gate.request("read_files","src/main.py",details); gate.approve(request_id)
        gate.require("read_files","src/main.py",details,request_id)
        with self.assertRaises(PermissionError): gate.require("read_files","src/main.py",details,request_id)

    async def test_worker_semaphore_queues_tasks_above_parallel_limit(self):
        active = 0
        peak = 0
        async def runner(task, report):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return task.task_id
        tasks = [AgentTask(str(index), "tester", {}) for index in range(12)]
        orchestrator = AgentOrchestrator(3, max_parallel=3)
        result = await orchestrator.run(tasks, runner)
        self.assertLessEqual(peak, 3)
        self.assertGreaterEqual(peak, 2)
        self.assertTrue(all(task.status == "completed" for task in result))
        self.assertEqual(orchestrator.last_summary["completed"], 12)


if __name__ == "__main__":
    unittest.main()
