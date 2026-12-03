"""Bounded cached-frame capture; encode only the first successful episode.

Capture never renders or calls the policy. Encoding occurs after episode work
has drained. Frame copies still have CPU/memory cost: async timing is not exact.
"""
from pathlib import Path

from protocol import write


class SuccessVideoRecorder:
    def __init__(self, output, cameras, max_bytes=512 * 1024**2):
        self.output = Path(output).resolve()
        self.cameras = tuple(dict.fromkeys(cameras))
        if not self.cameras or max_bytes < 1:
            raise ValueError('Video cameras and a positive memory limit are required')
        self.max_bytes = max_bytes
        self.saved = None
        self.frames = []
        self.stride = 1
        self.bytes = 0

    def begin_episode(self, episode):
        self.episode = episode
        self.frames = []
        self.bytes = 0
        self.stride = 1

    def capture(self, images, step):
        if self.saved is not None or step % self.stride:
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
        if self.saved is not None or not success:
            self.frames = []
            self.bytes = 0
            return None
        if not self.frames:
            raise ValueError('Successful episode has no captured video frames')
        # Retain the terminal image even when temporal subsampling skipped it.
        if self.frames[-1][0] != control_steps:
            last = tuple(images[name].copy() for name in self.cameras)
            self.frames.append((control_steps, last, sum(frame.nbytes for frame in last)))
        target = self.output / 'success_video.mp4'
        temporary = self.output / 'success_video.tmp.mp4'
        if target.exists() or temporary.exists():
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
        write(self.output / 'success_video.json', self.saved)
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
        if self.saved is None:
            write(self.output / 'success_video.json', {
                'recorded': False, 'reason': 'no_successful_episode',
                'wall_clock_timing_identical_to_no_video': False})
