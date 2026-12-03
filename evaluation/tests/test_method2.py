"""CPU-only protocol checks; no policy weights, simulator, or CUDA allocation."""
import ast
import __future__
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
from queue import Queue, Empty
import sys
import tempfile
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from protocol import EVALUATION_PROTOCOL, validate_result

try:
    import numpy as np
    from scipy.spatial.transform import Rotation
except ImportError:
    np = Rotation = None


def client_helpers():
    """Load the real numerical helpers without importing MuJoCo/WebSocket libraries."""
    source = ast.parse((HERE / 'evaluate.py').read_text(encoding='utf-8'))
    names = {'_interp_rotvec_geodesic', '_interp_single_arm_action', '_interp_dual_arm_action',
             'receive_actions', 'validate_server_metadata'}
    module = ast.Module(body=[node for node in source.body
                             if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    @dataclass
    class Action:
        action: object
        timestamp: int
        episode_id: int = 0
    namespace = {'np': np, 'R': Rotation, 'HAND_NEW_WEIGHT_FLOOR': 0.5,
                 'EVALUATION_PROTOCOL': EVALUATION_PROTOCOL, 'mp': SimpleNamespace(Queue=Queue),
                 'deque': deque, 'Empty': Empty, 'Action': Action, 'ActionChunk': Action}
    exec(compile(module, '<method2 helpers>', 'exec', flags=__future__.annotations.compiler_flag), namespace)
    return namespace


class ProtocolMetadataTests(unittest.TestCase):
    def test_archived_client_protocol_matches_public_entry(self):
        source = ast.parse((HERE / 'evaluate.py').read_text(encoding='utf-8'))
        protocol = next(ast.literal_eval(node.value) for node in source.body
                        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                            and target.id == 'EVALUATION_PROTOCOL' for target in node.targets))
        self.assertEqual(protocol, EVALUATION_PROTOCOL)

    def test_wrong_task_normalization_is_rejected(self):
        helper = client_helpers()['validate_server_metadata']
        metadata = {'evaluation_protocol': EVALUATION_PROTOCOL, 'action_horizon': 16,
                    'robot_type': 'single_arm', 'action_dim': 22,
                    'training_tasks': ['click_mouse', 'water_plant'],
                    'inference_task': 'water_plant', 'inference_regime': 'rand_obj'}
        with self.assertRaisesRegex(ValueError, 'metadata is selected'):
            helper(metadata, 'click_mouse', 'rand_obj', 'single_arm', 16)


@unittest.skipIf(np is None or Rotation is None, 'Numerical tests require numpy and scipy')
class BlendTests(unittest.TestCase):
    def setUp(self):
        self.helpers = client_helpers()

    def test_floor_applies_only_to_hands_on_both_sides(self):
        old, new = np.zeros(44), np.ones(44)
        old[[3, 4, 5, 25, 26, 27]] = 0
        new[[3, 4, 5, 25, 26, 27]] = 0
        for weight in (1/7, 3/7, 4/7, 6/7):
            action = self.helpers['_interp_dual_arm_action'](old, new, weight)
            np.testing.assert_allclose(action[:3], weight)
            np.testing.assert_allclose(action[22:25], weight)
            np.testing.assert_allclose(action[6:22], max(0.5, weight))
            np.testing.assert_allclose(action[28:44], max(0.5, weight))

    def test_rotation_follows_short_geodesic_across_pi(self):
        old = np.array([0., 0., np.deg2rad(179)])
        new = np.array([0., 0., np.deg2rad(-179)])
        midpoint = self.helpers['_interp_rotvec_geodesic'](old, new, 0.5)
        self.assertAlmostEqual(Rotation.from_rotvec(midpoint).magnitude(), np.pi, places=6)

    def test_delayed_chunk_alignment_and_old_episode_rejection(self):
        Action = self.helpers['Action']
        buffer = deque(Action(np.zeros(22), timestamp) for timestamp in range(3, 8))
        queue = Queue()
        stale = np.full((8, 22), 99.)
        queue.put(Action(stale, 0, episode_id=0))
        fresh = np.repeat(np.arange(1, 9, dtype=float)[:, None], 22, axis=1)
        fresh[:, 3:6] = 0
        queue.put(Action(fresh, 1, episode_id=1))
        self.helpers['receive_actions'](queue, buffer, 3, False, episode_id=1)
        self.assertEqual([row.timestamp for row in buffer], list(range(3, 9)))
        # Time 3 selects new index 2; overlap has 5 steps, thus arm 1/6 and hand 1/2.
        np.testing.assert_allclose(buffer[0].action[:3], 3/6)
        np.testing.assert_allclose(buffer[0].action[6:], 3/2)
        np.testing.assert_allclose(buffer[-1].action, fresh[-1])


class ResultValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.rows = [{'episode': index, 'success': index < 2} for index in range(5)]
        self.summary = {'complete': True, 'task': 'click_mouse', 'regime': 'rand_obj', 'seed': 0,
                        'evaluated_episodes': 5, 'successful_episodes': 2, 'success_rate': 0.4}
        self.metadata = {'evaluation_protocol': EVALUATION_PROTOCOL, 'record_video': False,
                         'randomize_dynamics': False, 'server_metadata': {'run_id': 'test'}}

    def save(self):
        for name, value in [('episodes', self.rows), ('summary', self.summary), ('run_metadata', self.metadata)]:
            (self.directory / (name + '.json')).write_text(json.dumps(value), encoding='utf-8')

    def test_complete_counts(self):
        self.save()
        self.assertEqual(validate_result(self.directory, 'click_mouse', 5, 0, 'test')['success_rate'], 0.4)

    def test_partial_set_is_not_counted_as_complete(self):
        self.rows.pop()
        self.save()
        with self.assertRaises(ValueError):
            validate_result(self.directory, 'click_mouse', 5, 0, 'test')

    def test_summary_cannot_claim_extra_success(self):
        self.summary.update(successful_episodes=3, success_rate=0.6)
        self.save()
        with self.assertRaises(ValueError):
            validate_result(self.directory, 'click_mouse', 5, 0, 'test')

    def test_different_policy_run_is_rejected(self):
        self.metadata['server_metadata']['run_id'] = 'another'
        self.save()
        with self.assertRaises(ValueError):
            validate_result(self.directory, 'click_mouse', 5, 0, 'test')

    def test_nonfinite_rate_is_rejected(self):
        self.summary['success_rate'] = float('nan')
        self.save()
        with self.assertRaises(ValueError):
            validate_result(self.directory, 'click_mouse', 5, 0, 'test')


if __name__ == '__main__':
    unittest.main(verbosity=2)
