"""Successful-video quotas and provenance-preserving import, without a simulator."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import write
from success_video import SuccessVideoRecorder

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'Frame tests require numpy')
class VideoQuotaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.frame = np.zeros((2, 2, 3), dtype=np.uint8)
        self.images = {'front': self.frame}

    def recorder(self, maximum=3):
        return SuccessVideoRecorder(self.output, ['front'], 4 * self.frame.nbytes,
                                    max_videos=maximum)

    def episode(self, recorder, number, success):
        recorder.begin_episode(number)
        recorder.capture(self.images, 0)
        with patch.object(recorder, '_encode', side_effect=lambda path: path.write_bytes(b'video')):
            return recorder.finish_episode(success, self.images, 1)

    def manifest(self):
        return json.loads((self.output / 'success_video.json').read_text())

    def import_old(self):
        (self.output / 'success_video.mp4').write_bytes(b'original')
        entry = {'recorded': True, 'episode': 9, 'path': 'success_video.mp4',
                 'imported': True, 'source_run': '/old/run', 'source_episode': 9,
                 'source_task': 'click_mouse', 'source_seed': 0,
                 'source_video_sha256': 'original-source-digest'}
        write(self.output / 'success_video.json', entry)
        return entry

    def test_collects_exactly_three_successes_with_failures_in_between(self):
        recorder = self.recorder()
        for number, success in enumerate([False, True, False, True, True]):
            result = self.episode(recorder, number, success)
            self.assertEqual(result is not None, success)
        self.assertEqual(recorder.count, 3)
        self.assertTrue(recorder.quota_reached)
        recorder.begin_episode(5)
        recorder.capture(self.images, 0)
        self.assertEqual(recorder.frames, [])
        self.assertIsNone(recorder.finish_episode(True, self.images, 1))
        self.assertEqual(sorted(p.name for p in self.output.glob('*.mp4')),
                         ['success_video_01.mp4', 'success_video_02.mp4', 'success_video_03.mp4'])
        manifest = self.manifest()
        self.assertEqual([row['episode'] for row in manifest['videos']], [1, 3, 4])
        self.assertEqual(manifest['count'], 3)
        self.assertEqual(manifest['max_videos'], 3)
        self.assertTrue(manifest['quota_reached'])

    def test_old_video_counts_towards_quota_and_preserves_provenance(self):
        original = self.import_old()
        recorder = self.recorder()
        self.assertEqual(recorder.count, 1)
        self.assertEqual(recorder.videos[0], original)
        self.assertFalse(recorder.quota_reached)
        self.assertEqual(self.episode(recorder, 0, True)['path'], 'success_video_02.mp4')
        self.assertEqual(self.episode(recorder, 1, True)['path'], 'success_video_03.mp4')
        self.assertEqual((self.output / 'success_video.mp4').read_bytes(), b'original')
        manifest = self.manifest()
        self.assertEqual(manifest['videos'][0], original)
        self.assertNotIn('imported', manifest['videos'][1])
        self.assertTrue(recorder.quota_reached)
        restored = self.recorder()
        self.assertEqual(restored.count, 3)
        self.assertTrue(restored.quota_reached)

    def test_missing_or_empty_imported_file_is_rejected(self):
        self.import_old()
        (self.output / 'success_video.mp4').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'missing or empty'):
            self.recorder()
        (self.output / 'success_video.mp4').unlink()
        with self.assertRaisesRegex(ValueError, 'missing or empty'):
            self.recorder()

    def test_import_rejects_duplicate_paths_and_bad_count(self):
        original = self.import_old()
        write(self.output / 'success_video.json', {
            'recorded': True, 'count': 2, 'videos': [original, original]})
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.recorder()
        write(self.output / 'success_video.json', {
            'recorded': True, 'count': 2, 'videos': [original]})
        with self.assertRaisesRegex(ValueError, 'count'):
            self.recorder()

    def test_numbered_video_is_never_overwritten(self):
        (self.output / 'success_video_01.mp4').write_bytes(b'preserve')
        recorder = self.recorder()
        with self.assertRaises(FileExistsError):
            self.episode(recorder, 0, True)
        self.assertEqual((self.output / 'success_video_01.mp4').read_bytes(), b'preserve')
        self.assertEqual(recorder.count, 0)

    def test_incomplete_collection_and_empty_collection_are_explicit(self):
        recorder = self.recorder()
        recorder.finish_task()
        self.assertFalse(self.manifest()['recorded'])
        self.assertEqual(self.manifest()['count'], 0)
        self.episode(recorder, 0, True)
        recorder.finish_task()
        self.assertEqual(self.manifest()['count'], 1)
        self.assertFalse(self.manifest()['quota_reached'])

    def test_quota_must_be_a_positive_integer(self):
        for maximum in [0, -1, True, 1.5, '3']:
            with self.subTest(maximum=maximum), self.assertRaises(ValueError):
                self.recorder(maximum)


if __name__ == '__main__':
    unittest.main(verbosity=2)
