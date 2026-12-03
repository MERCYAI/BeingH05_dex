"""Preserve prior successful demonstrations without mixing checkpoint identities."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import write
from run import import_task_videos, plan_video_imports


class VideoImportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'old'
        self.task = self.source / 'click_mouse'
        self.task.mkdir(parents=True)
        self.old_plan = {'checkpoint_identity': {'model': 'same'},
                         'evaluation_protocol': {'id': 'method2'}, 'seed': 0}
        write(self.source / 'plan.json', self.old_plan)
        write(self.task / 'episodes.json', [
            {'episode': 0, 'success': True, 'success_video': 'success_video.mp4'}])
        write(self.task / 'success_video.json', {
            'recorded': True, 'episode': 0, 'path': 'success_video.mp4'})
        (self.task / 'success_video.mp4').write_bytes(b'original-video')
        self.args = SimpleNamespace(import_success_videos=self.source, success_video_count=3)
        self.plan = {**self.old_plan, 'tasks': ['click_mouse'], 'success_video_count': 3}

    def test_import_preserves_source_and_tracks_provenance(self):
        self.plan['imported_success_videos'] = plan_video_imports(self.args, self.plan)
        item = self.plan['imported_success_videos']['click_mouse'][0]
        self.assertTrue(item['imported'])
        self.assertEqual(item['source_episode'], 0)
        output = self.root / 'new'
        import_task_videos(output, 'click_mouse', self.plan)
        self.assertEqual((output / 'click_mouse/success_video.mp4').read_bytes(), b'original-video')
        self.assertEqual((self.task / 'success_video.mp4').read_bytes(), b'original-video')

    def test_mismatched_checkpoint_cannot_supply_a_video(self):
        self.plan['checkpoint_identity'] = {'model': 'different'}
        with self.assertRaises(ValueError):
            plan_video_imports(self.args, self.plan)

    def test_failed_episode_cannot_supply_a_success_video(self):
        write(self.task / 'episodes.json', [{'episode': 0, 'success': False}])
        with self.assertRaises(ValueError):
            plan_video_imports(self.args, self.plan)

    def test_video_changed_after_planning_is_rejected(self):
        self.plan['imported_success_videos'] = plan_video_imports(self.args, self.plan)
        (self.task / 'success_video.mp4').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            import_task_videos(self.root / 'new', 'click_mouse', self.plan)


if __name__ == '__main__':
    unittest.main()
