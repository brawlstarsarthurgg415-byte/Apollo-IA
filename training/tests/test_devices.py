import unittest
from types import SimpleNamespace

from apollo.devices import resolve_device_plan


class FakeCuda:
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def device_count():
        return 2

    @staticmethod
    def get_device_name(index):
        return f"Fake accelerator {index}"


class DeviceSelectionTests(unittest.TestCase):
    def setUp(self):
        self.fake_torch = SimpleNamespace(
            cuda=FakeCuda(),
            version=SimpleNamespace(hip=None),
            backends=SimpleNamespace(mps=None),
        )

    def test_auto_uses_two_gpus_for_compatible_training_batch(self):
        plan = resolve_device_plan(self.fake_torch, "auto", "training", batch_size=8)
        self.assertEqual(plan.device_ids, [0, 1])
        self.assertTrue(plan.data_parallel)
        self.assertEqual(len(plan.used), 2)

    def test_auto_falls_back_to_one_gpu_for_single_sequence_generation(self):
        plan = resolve_device_plan(self.fake_torch, "auto", "generation", batch_size=1)
        self.assertEqual(plan.device_ids, [0])
        self.assertFalse(plan.data_parallel)
        self.assertIn("não oferece paralelismo", plan.warning)

    def test_explicit_two_gpu_generation_warns_and_uses_one(self):
        plan = resolve_device_plan(self.fake_torch, "two", "generation", batch_size=1)
        self.assertEqual(plan.device_ids, [0])
        self.assertFalse(plan.data_parallel)
        self.assertIn("Duas GPUs não são compatíveis", plan.warning)

    def test_two_gpu_training_with_small_batch_warns(self):
        plan = resolve_device_plan(self.fake_torch, "two", "training", batch_size=1)
        self.assertEqual(plan.device_ids, [0])
        self.assertFalse(plan.data_parallel)
        self.assertIn("batch_size < 2", plan.warning)


if __name__ == "__main__":
    unittest.main()
