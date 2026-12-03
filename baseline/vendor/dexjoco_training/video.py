"""Decode exactly the requested RGB frames from shared LeRobot v3 AV1 files.

Being-H05's torchvision_av branch returns every frame from the preceding
keyframe rather than selecting timestamps. This decoder bounds timestamp error
and returns one image per requested time, including duplicate padded times.
"""
import numpy as np
import av
import os


def get_frames_pyav(video_path, timestamps):
    requested = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if not len(requested) or not np.isfinite(requested).all() or np.any(requested < 0):
        raise ValueError("Expected nonempty, finite, nonnegative video timestamps")
    order = np.argsort(requested, kind="stable")
    targets = requested[order]
    decoded = []
    errors = []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        # One short random-access decode per sample: multiplying the decoder's
        # automatic CPU-sized thread pool by every DataLoader worker is costly.
        threads = int(os.environ.get("DEXJOCO_VIDEO_THREADS", "1"))
        if not 1 <= threads <= 8:
            raise ValueError("DEXJOCO_VIDEO_THREADS must be between 1 and 8")
        stream.codec_context.thread_count = threads
        fps = float(stream.average_rate or stream.base_rate or 30)
        tolerance = 0.55 / fps + 1e-4
        container.seek(max(0, int(np.floor(targets[0] / float(stream.time_base)))),
                       stream=stream, backward=True, any_frame=False)
        previous = None
        previous_time = None
        target_index = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            current_time = float(frame.pts * frame.time_base)
            while target_index < len(targets) and current_time >= targets[target_index]:
                target = targets[target_index]
                if previous is not None and abs(previous_time - target) < abs(current_time - target):
                    selected, selected_time = previous, previous_time
                else:
                    selected, selected_time = frame, current_time
                error = abs(selected_time - target)
                if error > tolerance:
                    raise ValueError(f"Video timestamp mismatch: requested {target:.6f}, decoded {selected_time:.6f} in {video_path}")
                decoded.append(selected.to_ndarray(format="rgb24"))
                errors.append(error)
                target_index += 1
            if target_index == len(targets):
                break
            previous, previous_time = frame, current_time
        while target_index < len(targets) and previous is not None:
            error = abs(previous_time - targets[target_index])
            if error > tolerance:
                raise ValueError(f"Video ended before requested time {targets[target_index]:.6f} in {video_path}")
            decoded.append(previous.to_ndarray(format="rgb24"))
            errors.append(error)
            target_index += 1
    if len(decoded) != len(targets):
        raise ValueError(f"No decodable frames for requested timestamps in {video_path}")
    inverse = np.argsort(order)
    return np.stack(decoded, axis=0)[inverse]
