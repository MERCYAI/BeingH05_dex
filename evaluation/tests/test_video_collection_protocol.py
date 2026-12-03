"""Video quotas must count saved successful episodes, including verified imports."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import EVALUATION_PROTOCOL, sha, validate_result, write


class VideoQuotaValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.rows = [
            {'episode': 0, 'success': False},
            {'episode': 1, 'success': True, 'success_video': 'success_video_02.mp4'},
            {'episode': 2, 'success': True, 'success_video': 'success_video_03.mp4'},
        ]
        self.videos = [
            {'recorded': True, 'episode': 4, 'path': 'success_video.mp4', 'imported': True,
             'source_run': '/source/run', 'source_task': 'click_mouse', 'source_episode': 4,
             'source_seed': 0},
            {'recorded': True, 'episode': 1, 'path': 'success_video_02.mp4'},
            {'recorded': True, 'episode': 2, 'path': 'success_video_03.mp4'},
        ]
        for video in self.videos:
            (self.output / video['path']).write_bytes(video['path'].encode())
        self.videos[0]['source_video_sha256'] = sha(self.output / self.videos[0]['path'])
        self.summary = {
            'complete': True, 'task': 'click_mouse', 'regime': 'rand_obj', 'seed': 1000,
            'evaluated_episodes': 3, 'successful_episodes': 2, 'success_rate': None,
            'evaluation_scope': 'success_video_collection', 'episodes_limit': 200,
            'stop_after_video_quota': True, 'success_video_quota': 3,
            'success_videos_collected': 3, 'imported_success_videos': 1,
            'video_quota_reached': True, 'attempt_budget_exhausted': False,
        }
        self.metadata = {
            'evaluation_protocol': EVALUATION_PROTOCOL, 'record_video': True,
            'success_video_only': True, 'video_capture_timing_equivalent_to_no_video': False,
            'stop_after_video_quota': True, 'success_video_count': 3,
            'randomize_dynamics': False, 'server_metadata': {'run_id': 'new-run'},
        }

    def save(self):
        manifest = {**(self.videos[0] if self.videos else {'recorded': False}),
                    'videos': self.videos, 'count': len(self.videos), 'max_videos': 3,
                    'quota_reached': len(self.videos) == 3}
        for name, data in [('episodes', self.rows), ('summary', self.summary),
                           ('run_metadata', self.metadata), ('success_video', manifest)]:
            write(self.output / (name + '.json'), data)

    def validate(self, episodes=200):
        self.save()
        return validate_result(self.output, 'click_mouse', episodes, 1000, 'new-run',
                               success_video=True, success_video_count=3,
                               stop_after_video_quota=True)

    def test_imported_episode_need_not_exist_in_new_episode_log(self):
        result = self.validate()
        self.assertTrue(result['complete'])
        self.assertIsNone(result['success_rate'])

    def test_changed_imported_video_is_rejected(self):
        (self.output / 'success_video.mp4').write_bytes(b'different bytes')
        with self.assertRaisesRegex(ValueError, 'provenance'):
            self.validate()

    def test_failed_episode_cannot_supply_success_video(self):
        self.videos[1]['episode'] = 0
        with self.assertRaisesRegex(ValueError, 'successful episodes'):
            self.validate()

    def test_duplicate_video_path_is_rejected(self):
        self.videos[2]['path'] = self.videos[1]['path']
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.validate()

    def test_path_escape_is_rejected(self):
        self.videos[2]['path'] = '../outside.mp4'
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            self.validate()

    def test_task_must_stop_immediately_when_quota_is_saved(self):
        self.rows.append({'episode': 3, 'success': False})
        self.summary['evaluated_episodes'] = 4
        with self.assertRaisesRegex(ValueError, 'stop'):
            self.validate()

    def test_incomplete_quota_requires_exhausting_attempt_budget(self):
        self.videos.pop()
        self.rows.pop()
        self.summary.update(complete=False, evaluated_episodes=2, successful_episodes=1,
                            success_videos_collected=2, video_quota_reached=False,
                            attempt_budget_exhausted=True)
        with self.assertRaisesRegex(ValueError, 'attempt limit'):
            self.validate()
        self.summary['episodes_limit'] = 2
        self.assertFalse(self.validate(episodes=2)['complete'])

    def test_preimported_full_quota_does_not_require_more_episodes(self):
        for index, video in enumerate(self.videos):
            video.update(imported=True, source_run='/source/run', source_task='click_mouse',
                         source_episode=index, source_seed=0,
                         source_video_sha256=sha(self.output / video['path']))
        self.rows = []
        self.summary.update(evaluated_episodes=0, successful_episodes=0, imported_success_videos=3)
        self.assertTrue(self.validate()['complete'])

    def test_collection_must_not_publish_fixed_trial_success_rate(self):
        self.summary['success_rate'] = 2 / 3
        with self.assertRaisesRegex(ValueError, 'counts'):
            self.validate()


if __name__ == '__main__':
    unittest.main()
