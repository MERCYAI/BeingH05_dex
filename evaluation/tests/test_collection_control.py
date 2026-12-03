"""Exercise the evaluator's real task loop with a fake simulator and recorder."""
import __future__
import ast
from collections import deque
from contextlib import nullcontext, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parents[1]


class FakeQueue:
    def put(self, value):
        pass

    def empty(self):
        return True

    def cancel_join_thread(self):
        pass

    def close(self):
        pass


class FakeEvent:
    def set(self):
        pass

    def is_set(self):
        return False


class FakeProcess:
    def __init__(self, **kwargs):
        self.alive = False

    def start(self):
        self.alive = True

    def is_alive(self):
        return self.alive

    def join(self, timeout):
        pass

    def terminate(self):
        self.alive = False


class FakeEnvironment:
    def __init__(self, successes):
        self.successes = successes
        self.resets = 0
        self.closed = False

    def start(self):
        pass

    def reset(self):
        self.is_success = self.successes[self.resets]
        self.resets += 1
        self.is_done = True

    def get_obs(self):
        return {}

    def get_raw_images(self):
        return {}

    def stay(self, **kwargs):
        return None

    def close(self):
        self.closed = True


def evaluator_main(environment):
    """Use the real main body while keeping GPU/network/simulator imports out."""
    source = ast.parse((HERE / 'evaluate.py').read_text(encoding='utf-8'))
    module = ast.Module(body=[node for node in source.body
                             if isinstance(node, ast.FunctionDef) and node.name == 'main'],
                        type_ignores=[])
    namespace = {
        'os': os, 'Path': Path, 'json': json, 'hashlib': hashlib, 'deque': deque,
        'time': time, '_set_seed': lambda seed: None, 'UPSTREAM_COMMIT': 'test',
        'yaml': SimpleNamespace(safe_load=lambda handle: {
            'env_name': 'water_plant', 'camera_mapping': {'image': 'front'},
            'robot_type': 'single_arm', 'prompt': 'water the plant'}),
        'connect': lambda *a, **kw: nullcontext(SimpleNamespace(recv=lambda **kw: b'')),
        'msgpack_numpy': SimpleNamespace(unpackb=lambda message: {}),
        'validate_server_metadata': lambda *args: 22,
        'EVALUATION_PROTOCOL': {'id': 'test'},
        'DexJoCoOpenPIEnv': lambda **kwargs: environment,
        'mp': SimpleNamespace(Queue=FakeQueue, Event=FakeEvent, Process=FakeProcess),
        'Observation': lambda *args, **kwargs: None,
        'inference_process': lambda *args: None,
        'receive_actions': lambda *args, **kwargs: None,
    }
    exec(compile(module, '<evaluate task loop>', 'exec',
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace['main']


class CollectionControlTests(unittest.TestCase):
    def run_collection(self, successes, imported=0, **overrides):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        config = root / 'config.yaml'
        config.write_text('test config')
        output = root / 'task'
        environment = FakeEnvironment(successes)

        class Recorder:
            def __init__(self, path, cameras, max_bytes, max_videos=1):
                self.count = imported
                self.maximum = max_videos

            @property
            def quota_reached(self):
                return self.count >= self.maximum

            def begin_episode(self, episode):
                pass

            def capture(self, *args):
                pass

            def finish_episode(self, success, *args):
                if success and not self.quota_reached:
                    self.count += 1
                    return {'path': f'success_video_{self.count:02d}.mp4'}
                return None

            def finish_task(self):
                pass

        args = dict(config=config, output=output, episodes=len(successes),
                    seed=1000, record_video=False, success_video=True,
                    success_video_count=3, stop_after_video_quota=True)
        args.update(overrides)
        with patch.dict(sys.modules, {'success_video': SimpleNamespace(SuccessVideoRecorder=Recorder)}):
            with redirect_stdout(io.StringIO()):
                evaluator_main(environment)(**args)
        summary = json.loads((output / 'summary.json').read_text())
        rows = json.loads((output / 'episodes.json').read_text())
        metadata = json.loads((output / 'run_metadata.json').read_text())
        self.assertTrue(environment.closed)
        self.assertEqual(environment.resets, len(rows))
        return output, summary, rows, metadata

    def test_third_video_stops_before_another_episode(self):
        output, summary, rows, metadata = self.run_collection([False, True, False, True, True, True])
        self.assertEqual(len(rows), 5)
        self.assertEqual(summary['success_videos_collected'], 3)
        self.assertTrue(summary['complete'])
        self.assertTrue(summary['video_quota_reached'])
        self.assertIsNone(summary['success_rate'])
        self.assertEqual(list(output.glob('success_rate_*')), [])
        self.assertEqual(metadata['evaluation_scope'], 'success_video_collection')

    def test_imported_video_reduces_new_successes_needed(self):
        _, summary, rows, metadata = self.run_collection([False, True, True, True], imported=1)
        self.assertEqual(len(rows), 3)
        self.assertEqual(summary['successful_episodes'], 2)
        self.assertEqual(summary['success_videos_collected'], 3)
        self.assertEqual(summary['imported_success_videos'], 1)
        self.assertEqual(metadata['imported_success_videos'], 1)

    def test_already_full_collection_runs_no_extra_episode(self):
        _, summary, rows, _ = self.run_collection([True], imported=3)
        self.assertEqual(rows, [])
        self.assertEqual(summary['evaluated_episodes'], 0)
        self.assertTrue(summary['complete'])

    def test_exhausted_attempt_budget_does_not_claim_quota_complete(self):
        _, summary, rows, _ = self.run_collection([False, True, False])
        self.assertEqual(len(rows), 3)
        self.assertFalse(summary['complete'])
        self.assertTrue(summary['attempt_budget_exhausted'])
        self.assertFalse(summary['video_quota_reached'])

    def test_fixed_episode_mode_still_runs_after_video_quota(self):
        _, summary, rows, _ = self.run_collection([True, False, True, True],
                                                 success_video_count=1,
                                                 stop_after_video_quota=False)
        self.assertEqual(len(rows), 4)
        self.assertEqual(summary['success_videos_collected'], 1)
        self.assertAlmostEqual(summary['success_rate'], 0.75)
        self.assertEqual(summary['evaluation_scope'], 'fixed_episode_evaluation')

    def test_legacy_first_success_mode_remains_compatible(self):
        _, summary, rows, _ = self.run_collection([False, True, True],
                                                 success_video_count=1,
                                                 stop_after_video_quota=False,
                                                 stop_after_first_success=True)
        self.assertEqual(len(rows), 2)
        self.assertIsNone(summary['success_rate'])
        self.assertEqual(summary['evaluation_scope'], 'first_success_collection')


if __name__ == '__main__':
    unittest.main(verbosity=2)
