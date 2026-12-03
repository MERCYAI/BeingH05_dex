"""Method 2 configuration and validation; no simulator or tensor imports."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / 'experiments/hand_expert'
TASKS = {
    'single_arm': ['click_mouse', 'fold_glasses', 'hammer_nail', 'pick_bucket', 'pinch_tongs', 'water_plant'],
    'dual_arm': ['bimanual_assembly', 'bimanual_hanoi', 'bimanual_microwave_cook', 'bimanual_photograph', 'bimanual_unlock_ipad'],
}
EVALUATION_PROTOCOL = {
    'id': 'async_h16_r4_flow4_handblend_floor05_v1',
    'arm_overlap': 'upstream_linear_xyz_geodesic_rotation',
    'hand_overlap': 'linear_with_new_weight_max_0.5_original_ramp',
    'hand_new_weight_floor': 0.5, 'action_horizon': 16, 'replan_steps_nominal': 4,
    'arm_flow_steps': 4, 'hand_flow_steps': 4,
    'seed_rule': 'seed + task-local request index',
    'historical_comparison_is_strictly_paired': False,
    'success_rate_improvement_verified': False,
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def runtime_paths():
    # The historical baseline evaluation used this patched inference runtime too.
    return [EXPERIMENT / 'vendor/Being-H05', EXPERIMENT / 'vendor', EXPERIMENT, ROOT]


def task_robot_type(task):
    for arm, tasks in TASKS.items():
        if task in tasks:
            return arm
    raise ValueError('Unknown original DexJoCo task: ' + task)


def _validate_video_collection(directory, task, rows, video, limit):
    videos = video.get('videos')
    if (not isinstance(videos, list) or len(videos) > limit
            or video.get('count') != len(videos) or video.get('max_videos') != limit
            or video.get('quota_reached') is not (len(videos) >= limit)
            or video.get('recorded') is not bool(videos)):
        raise ValueError('Invalid success video manifest: ' + task)
    paths, imported, current = set(), [], []
    for item in videos:
        name = item.get('path')
        if (not isinstance(name, str) or not name or name in ('.', '..')
                or '/' in name or '\\' in name or ':' in name or name in paths):
            raise ValueError('Unsafe or duplicate success video path: ' + task)
        path = directory / name
        if (item.get('recorded') is not True or path.is_symlink()
                or not path.is_file() or not path.stat().st_size):
            raise ValueError('A success video file is missing: ' + task)
        paths.add(name)
        if item.get('imported') is True:
            if (not isinstance(item.get('source_run'), str) or not item['source_run']
                    or item.get('source_task') != task
                    or type(item.get('source_episode')) is not int or item['source_episode'] < 0
                    or type(item.get('source_seed')) is not int or item['source_seed'] < 0
                    or item.get('source_video_sha256') != sha(path)):
                raise ValueError('Imported success video provenance is invalid: ' + task)
            imported.append(item)
        else:
            current.append(item)
    sources = {(item['source_run'], item['source_task'], item['source_episode']) for item in imported}
    if len(sources) != len(imported):
        raise ValueError('The same source episode cannot count twice: ' + task)
    successful = [row for row in rows if row['success']][:limit - len(imported)]
    if (len(current) != len(successful)
            or any(item.get('episode') != row['episode']
                   or item['path'] != row.get('success_video')
                   for item, row in zip(current, successful))):
        raise ValueError('Success videos do not match successful episodes: ' + task)
    return len(videos), len(imported)


def validate_result(task_output, task, episodes, seed, run_id, *, success_video=False,
                    stop_after_first_success=False, success_video_count=1,
                    stop_after_video_quota=False):
    if (type(success_video_count) is not int or success_video_count < 1
            or (stop_after_video_quota and (not success_video or stop_after_first_success))
            or (stop_after_first_success and success_video_count != 1)):
        raise ValueError('Invalid success video collection options')
    directory = Path(task_output)
    summary, rows, metadata = [read(directory / name) for name in
                               ('summary.json', 'episodes.json', 'run_metadata.json')]
    evaluated = len(rows)
    collection = stop_after_first_success or stop_after_video_quota
    expected_count = evaluated if collection else episodes
    complete_valid = type(summary.get('complete')) is bool if stop_after_video_quota else summary.get('complete') is True
    if (not complete_valid or summary.get('task') != task
            or summary.get('regime') != 'rand_obj' or summary.get('seed') != seed
            or not (0 if stop_after_video_quota else 1) <= evaluated <= episodes or evaluated != expected_count
            or summary.get('evaluated_episodes') != evaluated
            or [row['episode'] for row in rows] != list(range(evaluated))
            or any(type(row.get('success')) is not bool for row in rows)):
        raise ValueError('Incomplete or inconsistent task results: ' + task)
    successes = sum(row['success'] for row in rows)
    rate = summary.get('success_rate')
    if stop_after_video_quota:
        valid_rate = (rate is None and summary.get('evaluation_scope') == 'success_video_collection'
                      and summary.get('stop_after_video_quota') is True
                      and summary.get('success_video_quota') == success_video_count
                      and summary.get('episodes_limit') == episodes)
    elif stop_after_first_success:
        valid_rate = (rate is None and summary.get('evaluation_scope') == 'first_success_collection'
                      and summary.get('stop_after_first_success') is True
                      and summary.get('episodes_limit') == episodes
                      and ((successes == 1 and rows[-1]['success'] is True)
                           or (successes == 0 and evaluated == episodes)))
    else:
        valid_rate = (type(rate) in (int, float) and math.isfinite(rate)
                      and abs(rate - successes / episodes) <= 1e-12)
    if (summary.get('successful_episodes') != successes or not valid_rate
            or metadata.get('evaluation_protocol') != EVALUATION_PROTOCOL
            or metadata.get('record_video') is not success_video
            or bool(metadata.get('stop_after_first_success')) != stop_after_first_success
            or bool(metadata.get('stop_after_video_quota')) != stop_after_video_quota
            or metadata.get('success_video_count', 1) != success_video_count
            or metadata.get('randomize_dynamics') is not False
            or metadata.get('server_metadata', {}).get('run_id') != run_id):
        raise ValueError('Result counts or actual method-2 runtime disagree: ' + task)
    if success_video:
        video = read(directory / 'success_video.json')
        if (metadata.get('success_video_only') is not True
                or metadata.get('video_capture_timing_equivalent_to_no_video') is not False):
            raise ValueError('Video capture metadata is missing: ' + task)
        if success_video_count > 1 or stop_after_video_quota:
            count, imported = _validate_video_collection(directory, task, rows, video, success_video_count)
            if stop_after_video_quota:
                reached = count == success_video_count
                if (summary.get('success_videos_collected') != count
                        or summary.get('imported_success_videos') != imported
                        or summary.get('video_quota_reached') is not reached
                        or summary.get('complete') is not reached
                        or summary.get('attempt_budget_exhausted') is not (not reached and evaluated == episodes)
                        or (not reached and evaluated != episodes)
                        or (reached and imported == count and evaluated != 0)
                        or (reached and imported < count and (not rows or not rows[-1]['success']
                            or successes != count - imported))):
                    raise ValueError('Collection did not stop at its video quota or attempt limit: ' + task)
        elif successes:
            first = next(row['episode'] for row in rows if row['success'])
            path = directory / 'success_video.mp4'
            if (video.get('recorded') is not True or video.get('episode') != first
                    or video.get('path') != path.name or path.is_symlink()
                    or not path.is_file() or path.stat().st_size == 0
                    or rows[first].get('success_video') != path.name):
                raise ValueError('The first successful episode video is missing: ' + task)
        elif video.get('recorded') is not False or (directory / 'success_video.mp4').exists():
            raise ValueError('A failed task cannot claim a success video: ' + task)
    return summary
