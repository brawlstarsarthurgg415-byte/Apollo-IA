import tempfile
import unittest
from pathlib import Path
from apollo.runtime import (
    PersistentJobStore,estimate_worker_slots,load_config,save_config,set_persistence,persistence_state,
)


class RuntimeTests(unittest.TestCase):
    def test_config_persists_and_indefinite_mode_has_no_expiry(self):
        with tempfile.TemporaryDirectory() as temp:
            from apollo import runtime
            original=runtime.state_dir
            runtime.state_dir=lambda:Path(temp)
            try:
                config=load_config(); config["runtime_mode"]="termux"; save_config(config)
                config=load_config(); set_persistence(config,True,None)
                enabled,label=persistence_state(config)
                self.assertTrue(enabled); self.assertIn("sem prazo",label)
                self.assertIsNone(config["persistent_expires_at"])
            finally:
                runtime.state_dir=original

    def test_job_never_claims_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            store=PersistentJobStore(Path(temp)); job=store.create("Revisar módulo")
            self.assertEqual(job["status"],"blocked")
            self.assertIn("nenhuma execução",job["message"])
            self.assertEqual(store.pause(job["id"])["status"],"paused")
            self.assertEqual(store.resume(job["id"])["status"],"blocked")
            self.assertEqual(store.stop(job["id"])["status"],"stopped")

    def test_interrupted_running_job_is_recovered_as_paused(self):
        with tempfile.TemporaryDirectory() as temp:
            store=PersistentJobStore(Path(temp))
            store.state["jobs"]=[{"id":"abc","status":"running","events":[]}]
            store.save()
            recovered=PersistentJobStore(Path(temp))
            self.assertEqual(recovered.state["jobs"][0]["status"],"paused")

    def test_worker_estimate_respects_requested_worker_cap(self):
        config={"cpu_budget":64,"memory_budget_mb":100000,"memory_per_worker_mb":256,"max_worker_slots":30}
        slots,_=estimate_worker_slots(config,{"cpu_count":64,"available_memory_mb":100000})
        self.assertEqual(slots,30)


if __name__ == "__main__":
    unittest.main()
