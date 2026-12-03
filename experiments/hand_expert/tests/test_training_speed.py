"""Boundary checks for the isolated training runtime's synchronous step limit."""
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "hand_speed_runtime", ROOT / "vendor/dexjoco_training/runtime_support.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class TrainingSpeedTests(unittest.TestCase):
    def test_same_update_limit_needs_no_cuda_or_collective(self):
        # These must also work on a CPU host with no process group: every rank
        # has the same completed-update counter and hence the same decision.
        device = "deliberately-invalid-device"
        self.assertIsNone(runtime.distributed_stop_reason(0, 50000, None, device))
        self.assertIsNone(runtime.distributed_stop_reason(49999, 50000, None, device))
        self.assertEqual(runtime.distributed_stop_reason(50000, 50000, None, device), "max_steps")
        self.assertEqual(runtime.distributed_stop_reason(50001, 50000, None, device), "max_steps")

    def test_no_recomputation_config_preserves_freezing_and_partition(self):
        from beingh_hand_expert.configuration import load_config, validate_partition, read_json
        single = load_config(ROOT / "configs/single_arm.json", ROOT)
        dual = load_config(ROOT / "configs/dual_arm.json", ROOT)
        self.assertFalse(single["training"]["gradient_checkpointing"])
        self.assertFalse(dual["training"]["gradient_checkpointing"])
        for config in (single, dual):
            self.assertTrue(config["training"]["freeze_vlm"])
            self.assertTrue(config["training"]["train_native_action_branch"])
        validate_partition([single, dual], read_json(ROOT / "configs/source_data_manifest.json"))


if __name__ == "__main__":
    unittest.main()
