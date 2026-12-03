"""CPU checks for selective recording, stop rules, and checkpoint step identity."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from protocol import EVALUATION_PROTOCOL, TASKS, validate_result, write
from run import environments, interpreter_path, make_plan
from success_video import SuccessVideoRecorder

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'Frame tests require numpy')
class CaptureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / 'task'
        self.output.mkdir()
        self.frame = np.zeros((2, 2, 3), dtype=np.uint8)
        self.recorder = SuccessVideoRecorder(self.output, ['front'], 4 * self.frame.nbytes)

    def test_failed_and_extra_episodes_do_not_write_videos(self):
        recorder = self.recorder
        recorder.begin_episode(0)
        recorder.capture({'front': self.frame}, 0)
        self.assertIsNone(recorder.finish_episode(False, {'front': self.frame}, 1))
        self.assertEqual(list(self.output.iterdir()), [])
        recorder.begin_episode(1)
        recorder.capture({'front': self.frame}, 0)
        with patch.object(recorder, '_encode', side_effect=lambda path: path.write_bytes(b'video')) as encode:
            saved = recorder.finish_episode(True, {'front': self.frame}, 1)
            recorder.begin_episode(2)
            recorder.capture({'front': self.frame}, 0)
            self.assertIsNone(recorder.finish_episode(True, {'front': self.frame}, 1))
            self.assertEqual(encode.call_count, 1)
        self.assertEqual(saved['episode'], 1)
        self.assertEqual([p.name for p in self.output.glob('*.mp4')], ['success_video.mp4'])
        self.assertEqual(recorder.frames, [])

    def test_capture_copies_cache_without_mutating_it_and_bounds_ram(self):
        recorder = self.recorder
        recorder.begin_episode(0)
        for step in range(40):
            self.frame.fill(step)
            recorder.capture({'front': self.frame}, step)
            self.assertLessEqual(recorder.bytes, recorder.max_bytes)
        self.assertGreater(recorder.stride, 1)
        self.assertEqual(recorder.frames[0][0], 0)
        self.assertEqual(int(recorder.frames[0][1][0][0, 0, 0]), 0)
        self.assertEqual(int(self.frame[0, 0, 0]), 39)

    def test_encoder_failure_cleans_only_its_own_temporary_file(self):
        unrelated = self.root / 'unrelated.mp4'
        unrelated.write_bytes(b'preserve')
        other = self.output / 'other.mp4'
        other.write_bytes(b'preserve')
        recorder = self.recorder
        recorder.begin_episode(0)
        recorder.capture({'front': self.frame}, 0)
        def fail(path):
            path.write_bytes(b'partial')
            raise RuntimeError('encoder failed')
        with patch.object(recorder, '_encode', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'encoder failed'):
                recorder.finish_episode(True, {'front': self.frame}, 1)
        self.assertFalse((self.output / 'success_video.tmp.mp4').exists())
        self.assertEqual(unrelated.read_bytes(), b'preserve')
        self.assertEqual(other.read_bytes(), b'preserve')

    def test_existing_video_is_never_overwritten(self):
        target = self.output / 'success_video.mp4'
        target.write_bytes(b'preserve')
        self.recorder.begin_episode(0)
        self.recorder.capture({'front': self.frame}, 0)
        with self.assertRaises(FileExistsError):
            self.recorder.finish_episode(True, {'front': self.frame}, 1)
        self.assertEqual(target.read_bytes(), b'preserve')


class CollectionResultTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.rows = [{'episode': 0, 'success': False},
                     {'episode': 1, 'success': True, 'success_video': 'success_video.mp4'}]
        self.summary = {'complete': True, 'task': 'click_mouse', 'regime': 'rand_obj', 'seed': 0,
                        'evaluated_episodes': 2, 'successful_episodes': 1, 'success_rate': None,
                        'evaluation_scope': 'first_success_collection', 'episodes_limit': 50,
                        'stop_after_first_success': True}
        self.metadata = {'evaluation_protocol': EVALUATION_PROTOCOL, 'record_video': True,
                         'success_video_only': True, 'stop_after_first_success': True,
                         'video_capture_timing_equivalent_to_no_video': False,
                         'randomize_dynamics': False, 'server_metadata': {'run_id': 'run'}}
        self.video = {'recorded': True, 'episode': 1, 'path': 'success_video.mp4'}
        (self.output / 'success_video.mp4').write_bytes(b'video')

    def save(self):
        for name, value in [('episodes', self.rows), ('summary', self.summary),
                            ('run_metadata', self.metadata), ('success_video', self.video)]:
            write(self.output / (name + '.json'), value)

    def test_success_collection_has_no_fixed_trial_success_rate(self):
        self.save()
        result = validate_result(self.output, 'click_mouse', 50, 0, 'run',
                                 success_video=True, stop_after_first_success=True)
        self.assertIsNone(result['success_rate'])
        with self.assertRaises(ValueError):
            validate_result(self.output, 'click_mouse', 50, 0, 'run', success_video=True)

    def test_later_success_cannot_replace_first_success_video(self):
        self.video['episode'] = 2
        self.save()
        with self.assertRaisesRegex(ValueError, 'first successful'):
            validate_result(self.output, 'click_mouse', 50, 0, 'run',
                            success_video=True, stop_after_first_success=True)

    def test_fixed_trials_with_video_keep_the_full_denominator(self):
        self.summary.update(success_rate=0.5, evaluation_scope='fixed_episode_evaluation',
                            stop_after_first_success=False, episodes_limit=2)
        self.metadata['stop_after_first_success'] = False
        self.save()
        result = validate_result(self.output, 'click_mouse', 2, 0, 'run', success_video=True)
        self.assertEqual(result['success_rate'], 0.5)


class PlanCheckpointStepsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        checkpoint = self.root / 'checkpoint'
        checkpoint.mkdir()
        (checkpoint / 'model.safetensors').write_bytes(b'test-only')
        write(checkpoint / 'config.json', {'action_chunk_length': 16})
        write(checkpoint / 'dexjoco_contract.json', {
            'training_datasets': [{'task': task} for tasks in TASKS.values() for task in tasks],
            'training_steps': 15000})
        write(checkpoint / 'dexjoco_metadata.json', {'test': True})
        write(checkpoint / 'runtime_state.json', {'completed_updates': 15000})
        self.continuation = {'base_training_steps': 50000, 'additional_training_steps': 20000,
                             'completed_updates': 15000, 'cumulative_training_steps': 65000}
        write(checkpoint / 'continuation.json', self.continuation)
        configs = self.root / 'dexjoco/configs/rand_obj'
        configs.mkdir(parents=True)
        (configs / 'click_mouse.yaml').write_text('test config\n')
        self.args = argparse.Namespace(episodes=50, seed=0, gpus=[0], port_base=19000,
            policy='baseline', robot_type='single_arm', tasks=['click_mouse'], checkpoint=checkpoint,
            dexjoco_root=self.root / 'dexjoco', success_video=True, stop_after_first_success=False,
            video_buffer_mib=512)

    def test_stage_and_cumulative_steps_are_distinct_and_hashed(self):
        plan = make_plan(self.args)
        self.assertEqual(plan['checkpoint_stage_step'], 15000)
        self.assertEqual(plan['checkpoint_step'], 65000)
        self.assertIn('continuation.json', plan['checkpoint_identity'])
        self.assertIn('runtime_state.json', plan['checkpoint_identity'])
        self.assertEqual(plan['episodes_per_task'], 50)
        self.assertEqual(plan['evaluation_scope'], 'fixed_episode_evaluation')

    def test_mismatched_cumulative_steps_are_rejected(self):
        self.continuation['cumulative_training_steps'] = 70000
        write(self.args.checkpoint / 'continuation.json', self.continuation)
        with self.assertRaisesRegex(ValueError, 'cumulative'):
            make_plan(self.args)


class InterpreterPathTests(unittest.TestCase):
    def test_virtualenv_python_symlink_is_preserved_for_explicit_and_path_lookup(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            system_python = directory / 'system-python'
            system_python.write_text('test executable')
            link = directory / '.venv/bin/python'
            link.parent.mkdir(parents=True)
            (link.parent.parent / 'pyvenv.cfg').write_text('home = /system\n')
            try:
                link.symlink_to(system_python)
            except OSError as error:
                self.skipTest('This host cannot create test symlinks: ' + str(error))
            expected = os.path.abspath(link)
            self.assertNotEqual(str(link.resolve()), expected)
            self.assertEqual(interpreter_path(link), expected)
            with patch('run.shutil.which', return_value=str(link)):
                self.assertEqual(interpreter_path('python'), expected)

    def test_relative_and_home_paths_are_absolute_without_realpath(self):
        with patch('run.os.path.expanduser', return_value='.venv/bin/python'), \
                patch.object(Path, 'resolve', side_effect=AssertionError('Do not dereference Python')):
            self.assertEqual(interpreter_path('~/.venv/bin/python'), os.path.abspath('.venv/bin/python'))


class RuntimeEnvironmentTests(unittest.TestCase):
    def test_policy_and_simulator_both_include_openpi_wire_client(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {'PYTHONPATH': 'existing-path'}):
            dexjoco = Path(temporary) / 'dexjoco'
            server, simulator = environments(argparse.Namespace(dexjoco_root=dexjoco))
            client = str(dexjoco.resolve() / 'openpi/packages/openpi-client/src')
            for env in (server, simulator):
                self.assertIn(client, env['PYTHONPATH'].split(os.pathsep))
                self.assertIn('existing-path', env['PYTHONPATH'].split(os.pathsep))
            # The policy only needs the lightweight wire client, not OpenPI training.
            self.assertNotIn(str(dexjoco.resolve()), server['PYTHONPATH'].split(os.pathsep))


if __name__ == '__main__':
    unittest.main(verbosity=2)
