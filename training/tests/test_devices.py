import unittest
from types import SimpleNamespace

from apollo.devices import resolve_device_plan


class FakeCuda:
    def __init__(self, count=2, available=True):
        self.count = count
        self.available = available

    def is_available(self):
        return self.available

    def device_count(self):
        return self.count

    def get_device_name(self, index):
        return f"Fake accelerator {index}"


def fake_torch(count=2, available=True):
    return SimpleNamespace(
        cuda=FakeCuda(count=count, available=available),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=None),
    )


class DeviceSelectionTests(unittest.TestCase):
    def test_auto_uses_two_gpus_with_selected_primary_index(self):
        plan = resolve_device_plan(fake_torch(), "auto", "training", batch_size=8, gpu_index=1)
        self.assertEqual(plan.device, "cuda:1")
        self.assertEqual(plan.device_ids, [1, 0])
        self.assertTrue(plan.data_parallel)

    def test_one_gpu_uses_requested_index(self):
        plan = resolve_device_plan(fake_torch(), "one", "training", batch_size=8, gpu_index=1)
        self.assertEqual(plan.device, "cuda:1")
        self.assertEqual(plan.device_ids, [1])
        self.assertFalse(plan.data_parallel)

    def test_two_gpus_keep_requested_gpu_as_primary(self):
        plan = resolve_device_plan(fake_torch(), "two", "training", batch_size=8, gpu_index=1)
        self.assertEqual(plan.device, "cuda:1")
        self.assertEqual(plan.device_ids, [1, 0])
        self.assertEqual(plan.used[0], "cuda:1 — Fake accelerator 1")
        self.assertTrue(plan.data_parallel)

    def test_two_mode_falls_back_to_selected_single_gpu_when_only_one_exists(self):
        plan = resolve_device_plan(fake_torch(count=1), "two", "training", batch_size=8, gpu_index=0)
        self.assertEqual(plan.device, "cuda:0")
        self.assertEqual(plan.device_ids, [0])
        self.assertFalse(plan.data_parallel)
        self.assertIn("só há uma GPU", plan.warning)

    def test_auto_uses_selected_gpu_when_batch_cannot_be_split(self):
        plan = resolve_device_plan(fake_torch(), "auto", "training", batch_size=1, gpu_index=1)
        self.assertEqual(plan.device_ids, [1])
        self.assertFalse(plan.data_parallel)
        self.assertIn("batch_size < 2", plan.warning)

    def test_generation_with_two_requested_uses_selected_primary_only(self):
        plan = resolve_device_plan(fake_torch(), "two", "generation", batch_size=1, gpu_index=1)
        self.assertEqual(plan.device, "cuda:1")
        self.assertEqual(plan.device_ids, [1])
        self.assertFalse(plan.data_parallel)
        self.assertIn("não distribui o modelo", plan.warning)

    def test_two_mode_with_batch_one_falls_back_to_selected_gpu(self):
        plan = resolve_device_plan(fake_torch(), "two", "training", batch_size=1, gpu_index=1)
        self.assertEqual(plan.device_ids, [1])
        self.assertFalse(plan.data_parallel)
        self.assertIn("batch_size < 2", plan.warning)

    def test_out_of_range_index_falls_back_to_cpu_explicitly(self):
        plan = resolve_device_plan(fake_torch(count=2), "one", "training", gpu_index=2)
        self.assertEqual(plan.device, "cpu")
        self.assertEqual(plan.device_ids, [])
        self.assertIn("índices 0..1", plan.warning)

    def test_no_gpu_falls_back_to_cpu_for_all_modes(self):
        for mode in ("auto", "one", "two"):
            with self.subTest(mode=mode):
                plan = resolve_device_plan(fake_torch(count=0, available=False), mode, "training", batch_size=8)
                self.assertEqual(plan.device, "cpu")
                self.assertEqual(plan.device_ids, [])
                self.assertIsNotNone(plan.warning)

    def test_real_cpu_torch_runtime_falls_back_when_no_cuda_is_exposed(self):
        import torch
        if not torch.cuda.is_available():
            for mode in ("auto", "one", "two"):
                with self.subTest(mode=mode):
                    plan = resolve_device_plan(torch, mode, "training", batch_size=8, gpu_index=0)
                    self.assertEqual(plan.device, "cpu")
                    self.assertEqual(plan.device_ids, [])

    def test_negative_gpu_index_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-negative"):
            resolve_device_plan(fake_torch(), "one", "training", gpu_index=-1)


if __name__ == "__main__":
    unittest.main()
