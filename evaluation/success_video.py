"""Bounded cached-frame capture; keep a requested number of successful episodes.

Capture never renders or calls the policy. Encoding occurs after episode work
has drained. Frame copies still have CPU/memory cost: async timing is not exact.
"""
from pathlib import Path

from protocol import read, write


class SuccessVideoRecorder:
    def __init__(self, output, cameras, max_bytes=512 * 1024**2, max_videos=1):
        self.output = Path(output).resolve()
        self.cameras = tuple(dict.fromkeys(cameras))
        if not self.cameras or max_bytes < 1:
            raise ValueError('Video cameras and a positive memory limit are required')
        if type(max_videos) is not int or max_videos < 1:
            raise ValueError('The successful-video quota must be a positive integer')
        self.max_bytes = max_bytes
        self.max_videos = max_videos
        self.videos = []
        self.saved = None
        self.frames = []
        self.stride = 1
        self.bytes = 0
        self._load_existing()

    @property
    def count(self):
        return len(self.videos)

    @property
    def quota_reached(self):
        return self.count >= self.max_videos

    def _load_existing(self):
        """Accept explicitly staged video metadata, including the old single file."""
        manifest = self.output / 'success_video.json'
        if not manifest.exists():
            return
        if manifest.is_symlink():
            raise ValueError('Imported video metadata must be a regular local file')
        data = read(manifest)
        if not isinstance(data, dict):
            raise ValueError('Imported video metadata must be an object')
        rows = data.get('videos', [data] if data.get('recorded') is True else [])
        if (not isinstance(rows, list) or len(rows) > self.max_videos
                or data.get('recorded') is not bool(rows)
                or data.get('count', len(rows)) != len(rows)):
            raise ValueError('Imported successful-video count is inconsistent with the quota')
        seen = set()
        for original in rows:
            if not isinstance(original, dict):
                raise ValueError('Imported video entries must be objects')
            item = dict(original)
            name = item.get('path')
            if (item.get('recorded') is not True or type(item.get('episode')) is not int
                    or item['episode'] < 0 or not isinstance(name, str)
                    or '/' in name or '\\' in name or name in seen
                    or not name.endswith('.mp4') or Path(name).name != name):
                raise ValueError('Imported video identity is invalid')
            path = self.output / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                raise ValueError('Imported success video is missing or empty: ' + name)
            seen.add(name)
            item['imported'] = True
            self.videos.append(item)
        self.saved = self.videos[-1] if self.videos else None

    def _write_manifest(self):
        data = (dict(self.videos[0]) if self.videos else {
            'recorded': False, 'reason': 'no_successful_episode',
            'wall_clock_timing_identical_to_no_video': False})
        data.update(count=self.count, max_videos=self.max_videos,
                    quota_reached=self.quota_reached, videos=self.videos)
        write(self.output / 'success_video.json', data)

    def begin_episode(self, episode):
        self.episode = episode
        self.frames = []
        self.bytes = 0
        self.stride = 1

    def capture(self, images, step):
        if self.quota_reached or step % self.stride:
            return
        size = sum(images[name].nbytes for name in self.cameras)
        if size > self.max_bytes:
            raise ValueError('One video frame exceeds the configured capture memory limit')
        # Temporal subsampling bounds RAM even for unusually long failed trials.
        while self.bytes + size > self.max_bytes:
            self.stride *= 2
            self.frames = [row for row in self.frames if row[0] % self.stride == 0]
            self.bytes = sum(row[2] for row in self.frames)
            if step % self.stride:
                return
            if len(self.frames) == 1 and self.bytes + size > self.max_bytes:
                # A one-frame budget cannot retain both beginning and end.
                raise ValueError('Video memory limit must fit at least two camera frames')
        copies = tuple(images[name].copy() for name in self.cameras)
        self.frames.append((step, copies, size))
        self.bytes += size

    def finish_episode(self, success, images, control_steps):
        if self.quota_reached or not success:
            self.frames = []
            self.bytes = 0
            return None
        if not self.frames:
            raise ValueError('Successful episode has no captured video frames')
        # Retain the terminal image even when temporal subsampling skipped it.
        if self.frames[-1][0] != control_steps:
            last = tuple(images[name].copy() for name in self.cameras)
            self.frames.append((control_steps, last, sum(frame.nbytes for frame in last)))
        name = ('success_video.mp4' if self.max_videos == 1 else
                f'success_video_{self.count + 1:02d}.mp4')
        target = self.output / name
        temporary = target.with_suffix('.tmp.mp4')
        if target.exists() or target.is_symlink() or temporary.exists() or temporary.is_symlink():
            raise FileExistsError('Refusing to overwrite an existing video in this run')
        try:
            self._encode(temporary)
            temporary.replace(target)
        except BaseException:
            # This exact temporary file is the only file owned by this encoder.
            if temporary.is_file() and not temporary.is_symlink():
                temporary.unlink()
            raise
        self.saved = {
            'recorded': True, 'episode': self.episode, 'path': target.name,
            'cameras': list(self.cameras), 'source_control_steps': control_steps,
            'retained_frames': len(self.frames), 'temporal_stride': self.stride,
            'fps': 30 / self.stride, 'capture': 'cached_observation_frame_copy',
            'encoding': 'after_episode_inference_drain',
            'wall_clock_timing_identical_to_no_video': False,
        }
        self.videos.append(self.saved)
        self._write_manifest()
        self.frames = []
        self.bytes = 0
        return self.saved

    def _encode(self, path):
        import imageio.v2 as imageio
        import numpy as np
        # All camera views are shown side by side in one task video.
        with imageio.get_writer(path, fps=30 / self.stride, codec='libx264',
                                output_params=['-threads', '1']) as writer:
            for _, views, _ in self.frames:
                height = max(frame.shape[0] for frame in views)
                padded = [np.pad(frame, ((0, height - frame.shape[0]), (0, 0), (0, 0)))
                          for frame in views]
                writer.append_data(np.concatenate(padded, axis=1))

    def finish_task(self):
        self._write_manifest()
