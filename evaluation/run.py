"""Run method-2 closed-loop evaluation; fresh policy/simulator per task, no retries."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

from protocol import (ROOT, EXPERIMENT, TASKS, EVALUATION_PROTOCOL, read, write,
                      sha, runtime_paths, task_robot_type, validate_result)

HERE = Path(__file__).resolve().parent


def interpreter_path(value):
    """Make an executable absolute without following a virtualenv Python link."""
    value = os.path.expanduser(os.fspath(value))
    executable = shutil.which(value) if '/' not in value and '\\' not in value else value
    if executable is None:
        raise ValueError('Python executable not found: ' + value)
    # Path.resolve()/realpath would turn venv/bin/python into the system binary,
    # preventing Python from finding the venv's pyvenv.cfg and site-packages.
    return os.path.abspath(executable)


def make_plan(args):
    # Keep callers that construct older argparse namespaces compatible.
    args.success_video_count = getattr(args, 'success_video_count', 1)
    args.stop_after_video_quota = getattr(args, 'stop_after_video_quota', False)
    args.import_success_videos = getattr(args, 'import_success_videos', None)
    if args.episodes < 1 or args.seed < 0 or len(set(args.gpus)) != len(args.gpus) or not args.gpus:
        raise ValueError('Require positive episode count, nonnegative seed, and unique GPU IDs')
    if min(args.gpus) < 0 or not 1024 <= args.port_base <= 65535 - len(args.gpus) + 1:
        raise ValueError('GPU IDs or port range are invalid')
    if args.policy == 'expert' and args.robot_type == 'all':
        raise ValueError('Single/dual-arm expert checkpoints are separate; select one robot type')
    if args.stop_after_first_success and not args.success_video:
        raise ValueError('--stop-after-first-success requires --success-video')
    if args.success_video_count < 1:
        raise ValueError('--success-video-count must be positive')
    if (args.stop_after_video_quota or args.success_video_count != 1) and not args.success_video:
        raise ValueError('Video collection options require --success-video')
    if args.stop_after_first_success and (args.stop_after_video_quota or args.success_video_count != 1):
        raise ValueError('Choose first-success collection or video-quota collection')
    if args.import_success_videos and not args.stop_after_video_quota:
        raise ValueError('--import-success-videos requires --stop-after-video-quota')
    if args.video_buffer_mib < 1:
        raise ValueError('--video-buffer-mib must be positive')
    allowed = sum(TASKS.values(), []) if args.robot_type == 'all' else TASKS[args.robot_type]
    tasks = args.tasks or allowed
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks).issubset(allowed):
        raise ValueError('Tasks must be unique members of the selected robot type')
    checkpoint = args.checkpoint.expanduser().resolve()
    required = ['model.safetensors', 'config.json', 'dexjoco_contract.json', 'dexjoco_metadata.json']
    if args.policy == 'expert':
        required += ['hand_expert_manifest.json', 'allegro_kinematics.json']
    if any(not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size for name in required):
        raise ValueError('A complete trained DexJoCo checkpoint is required: ' + str(checkpoint))
    if args.policy == 'baseline' and (checkpoint / 'hand_expert_manifest.json').exists():
        raise ValueError('A separate-hand checkpoint must be evaluated with --policy expert')
    model_config = read(checkpoint / 'config.json')
    contract = read(checkpoint / 'dexjoco_contract.json')
    if model_config.get('action_chunk_length') != 16:
        raise ValueError('Method 2 requires an H16 checkpoint')
    trained = {item.get('task') for item in contract.get('training_datasets', [])}
    expected = set(sum(TASKS.values(), [])) if args.policy == 'baseline' else set(TASKS[args.robot_type])
    if trained != expected:
        raise ValueError('Checkpoint training task set does not match this policy')
    if args.policy == 'expert':
        descriptor = read(checkpoint / 'hand_expert_manifest.json')
        if descriptor.get('hand_expert', {}).get('robot_type') != args.robot_type:
            raise ValueError('Wrong single/dual-arm expert checkpoint')
    runtime = checkpoint / 'runtime_state.json'
    step = read(runtime).get('completed_updates') if runtime.exists() else contract.get('training_steps')
    if type(step) is not int or step < 1:
        raise ValueError('Checkpoint must record its completed training step')
    stage_step = step
    if runtime.exists():
        required.append('runtime_state.json')
    continuation = checkpoint / 'continuation.json'
    if continuation.exists():
        saved = read(continuation)
        base = saved.get('base_training_steps')
        cumulative = saved.get('cumulative_training_steps')
        if (type(base) is not int or base < 1 or type(cumulative) is not int
                or saved.get('completed_updates') != stage_step
                or cumulative != base + stage_step):
            raise ValueError('Continuation metadata does not match stage/cumulative checkpoint steps')
        step = cumulative
        required.append('continuation.json')
    dexjoco = args.dexjoco_root.expanduser().resolve()
    configs = {task: dexjoco / 'configs/rand_obj' / (task + '.yaml') for task in tasks}
    if not all(path.is_file() for path in configs.values()):
        raise ValueError('DexJoCo rand_obj configs are missing; run scripts/setup_sources.py first')
    plan = {
        'run_id': uuid.uuid4().hex, 'policy': args.policy, 'robot_type': args.robot_type,
        'checkpoint': str(checkpoint), 'checkpoint_step': step, 'checkpoint_stage_step': stage_step,
        'checkpoint_identity': {name: sha(checkpoint / name) for name in required},
        'tasks': tasks, 'task_configs': {key: str(value) for key, value in configs.items()},
        'task_config_sha256': {key: sha(value) for key, value in configs.items()},
        'episodes_per_task': args.episodes, 'total_episodes': args.episodes * len(tasks),
        'seed': args.seed, 'regime': 'rand_obj', 'record_video': args.success_video,
        'success_video_only': args.success_video,
        'stop_after_first_success': args.stop_after_first_success,
        'success_video_count': args.success_video_count,
        'stop_after_video_quota': args.stop_after_video_quota,
        'video_buffer_mib': args.video_buffer_mib,
        'evaluation_scope': ('success_video_collection' if args.stop_after_video_quota else
                             'first_success_collection' if args.stop_after_first_success else 'fixed_episode_evaluation'),
        'video_capture_timing_equivalent_to_no_video': not args.success_video,
        'render_environment': {
            **{name: os.environ.get(name) for name in
               ('__EGL_VENDOR_LIBRARY_FILENAMES', '__EGL_VENDOR_LIBRARY_DIRS', 'LD_LIBRARY_PATH')},
            'MUJOCO_GL': 'egl', 'PYOPENGL_PLATFORM': 'egl'},
        'randomize_dynamics': False, 'evaluation_protocol': EVALUATION_PROTOCOL,
        'evaluation_code_sha256': {name: sha(HERE / name) for name in
                                  ('evaluate.py', 'serve_policy.py', 'protocol.py', 'run.py', 'egl_devices.py', 'success_video.py')},
        'workers': [{'gpu': gpu, 'port': args.port_base + index,
                     'tasks': tasks[index::len(args.gpus)]} for index, gpu in enumerate(args.gpus)],
        'automatic_retry': False, 'reused_results': [],
    }
    plan['imported_success_videos'] = plan_video_imports(args, plan)
    return plan


def plan_video_imports(args, plan):
    """Reuse verified success clips without treating their episodes as new scores."""
    if not args.import_success_videos:
        return {}
    source = args.import_success_videos.expanduser().resolve()
    previous = read(source / 'plan.json')
    if (previous.get('checkpoint_identity') != plan['checkpoint_identity']
            or previous.get('evaluation_protocol') != plan['evaluation_protocol']):
        raise ValueError('Imported videos must use the same checkpoint and control protocol')
    imports = {}
    for task in plan['tasks']:
        directory = source / task
        manifest_path = directory / 'success_video.json'
        if not manifest_path.exists():
            continue
        manifest = read(manifest_path)
        videos = manifest.get('videos', [manifest] if manifest.get('recorded') else [])
        rows = read(directory / 'episodes.json')
        selected = []
        for video in videos[:args.success_video_count]:
            name = video.get('path', '')
            path = directory / name
            if (not name or Path(name).name != name or path.is_symlink()
                    or not path.is_file() or path.stat().st_size == 0
                    or video.get('recorded') is not True):
                raise ValueError('Invalid source success video: ' + str(path))
            if not video.get('imported'):
                matches = [row for row in rows if row.get('episode') == video.get('episode')]
                if (len(matches) != 1 or matches[0].get('success') is not True
                        or matches[0].get('success_video') != name):
                    raise ValueError('Source clip does not match a successful episode: ' + task)
            selected.append({**video, 'imported': True, 'source_run': str(source),
                             'source_task': task, 'source_episode': video.get('episode'),
                             'source_seed': previous['seed'], 'source_video_sha256': sha(path)})
        if selected:
            imports[task] = selected
    return imports


def import_task_videos(output, task, plan):
    videos = plan.get('imported_success_videos', {}).get(task, [])
    if not videos:
        return
    destination = output / task
    destination.mkdir(parents=True, exist_ok=False)
    for video in videos:
        source = Path(video['source_run']) / task / video['path']
        if sha(source) != video['source_video_sha256']:
            raise ValueError('Source success video changed after planning: ' + str(source))
        shutil.copy2(source, destination / video['path'])
    write(destination / 'success_video.json', {
        **videos[0], 'videos': videos, 'count': len(videos),
        'max_videos': plan['success_video_count'],
        'quota_reached': len(videos) >= plan['success_video_count']})


def environments(args):
    env = dict(os.environ)
    env.update(PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', BEINGH_MOT_ATTENTION='flash2',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               TOKENIZERS_PARALLELISM='false', MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
    base = [str(path) for path in runtime_paths()]
    old = env.get('PYTHONPATH')
    dexjoco = args.dexjoco_root.resolve()
    openpi_client = str(dexjoco / 'openpi/packages/openpi-client/src')
    server = dict(env, PYTHONPATH=os.pathsep.join(base + [openpi_client] + ([old] if old else [])))
    simulator = dict(env, PYTHONPATH=os.pathsep.join([
        str(dexjoco), str(dexjoco / 'dexjoco'),
        openpi_client] + ([old] if old else [])))
    return server, simulator


def devices(args, simulator_env):
    result = subprocess.run(['nvidia-smi', '-i', ','.join(map(str, args.gpus)),
                             '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, check=True, timeout=15)
    by_gpu = {int(row[0]): {'uuid': row[1].strip(), 'free_mib': int(row[2])}
              for row in csv.reader(io.StringIO(result.stdout)) if row}
    if set(by_gpu) != set(args.gpus):
        raise ValueError('Could not identify all requested physical GPUs')
    result = subprocess.run([args.sim_python, str(HERE / 'egl_devices.py')],
                            env=simulator_env, capture_output=True, text=True, check=True, timeout=30)
    egl = json.loads(result.stdout)
    for gpu, device in by_gpu.items():
        matching = [item['egl_index'] for item in egl if item['gpu_uuid'] == device['uuid']]
        if len(matching) != 1:
            raise ValueError('Cannot bind EGL to requested physical GPU ' + str(gpu))
        device['egl_index'] = matching[0]
    return by_gpu


def stop(child):
    if child is not None and child.poll() is None:
        for sig, timeout in ((signal.SIGTERM, 15), (signal.SIGKILL, 3)):
            if child.poll() is not None:
                break
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                break
            try:
                child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass


def run_task(task, worker, args, plan, plan_path, gpu, envs, cancel):
    output = args.output
    import_task_videos(output, task, plan)
    server_env, sim_env = [dict(env, CUDA_VISIBLE_DEVICES=gpu['uuid']) for env in envs]
    sim_env['MUJOCO_EGL_DEVICE_ID'] = str(gpu['egl_index'])
    port = worker['port']
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', port))
    server = client = None
    try:
        with (output / (task + '.server.log')).open('x') as sl, (output / (task + '.sim.log')).open('x') as cl:
            server = subprocess.Popen([args.policy_python, '-u', str(HERE / 'serve_policy.py'),
                '--plan', str(plan_path), '--task', task, '--port', str(port)], env=server_env,
                stdin=subprocess.DEVNULL, stdout=sl, stderr=subprocess.STDOUT, start_new_session=True)
            write(output / (task + '.processes.json'), {'phase': 'loading', 'server_pid': server.pid, 'gpu': worker['gpu']})
            deadline = time.monotonic() + args.load_timeout
            while True:
                if cancel.is_set():
                    raise RuntimeError('Evaluation cancelled')
                if server.poll() is not None:
                    raise RuntimeError('Policy failed to load; inspect ' + task + '.server.log')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/metadata', timeout=2) as stream:
                        metadata = json.load(stream)
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Policy readiness timed out')
                    cancel.wait(1)
                    continue
                if metadata.get('run_id') != plan['run_id'] or metadata.get('inference_task') != task:
                    raise ValueError('Port belongs to another policy/task')
                break
            video_args = (['--success-video', '--video-buffer-mib', str(args.video_buffer_mib),
                           '--success-video-count', str(args.success_video_count)]
                          if args.success_video else [])
            if args.stop_after_first_success:
                video_args.append('--stop-after-first-success')
            if args.stop_after_video_quota:
                video_args.append('--stop-after-video-quota')
            client = subprocess.Popen([args.sim_python, '-u', str(HERE / 'evaluate.py'),
                '--config', plan['task_configs'][task], '--output', str(output / task),
                '--episodes', str(args.episodes), '--seed', str(args.seed), '--port', str(port),
                '--action-horizon', '16', '--replan-steps', '4', '--inference-timeout', '60', '--no-video'] + video_args,
                env=sim_env, cwd=args.dexjoco_root, stdin=subprocess.DEVNULL,
                stdout=cl, stderr=subprocess.STDOUT, start_new_session=True)
            write(output / (task + '.processes.json'), {'phase': 'evaluating', 'server_pid': server.pid,
                  'client_pid': client.pid, 'gpu': worker['gpu'], 'egl_index': gpu['egl_index']})
            while client.poll() is None:
                if cancel.wait(1):
                    raise RuntimeError('Evaluation cancelled')
                if server.poll() is not None:
                    raise RuntimeError('Policy exited during evaluation')
            if client.returncode != 0:
                raise RuntimeError('Simulator failed; inspect ' + task + '.sim.log')
            return validate_result(output / task, task, args.episodes, args.seed, plan['run_id'],
                                   success_video=args.success_video,
                                   stop_after_first_success=args.stop_after_first_success,
                                   success_video_count=args.success_video_count,
                                   stop_after_video_quota=args.stop_after_video_quota)
    finally:
        code = client.poll() if client else None
        stop(client)
        stop(server)
        write(output / (task + '.exit.json'), {
            'client_pid': client.pid if client else None, 'server_pid': server.pid if server else None,
            'client_returncode_before_cleanup': code,
            'cleanup_complete': all(child is None or child.poll() is not None for child in (client, server)),
            'client_exit_pending': client is not None and client.poll() is None,
            'server_exit_pending': server is not None and server.poll() is None})
        if any(child is not None and child.poll() is None for child in (client, server)):
            raise RuntimeError('A child did not exit; inspect the recorded PIDs before another run')


def run(args, plan):
    if os.name != 'posix':
        raise RuntimeError('CUDA/MuJoCo closed-loop evaluation is supported on Linux')
    args.output.mkdir(parents=True, exist_ok=False)
    plan_path = args.output / 'plan.json'
    write(plan_path, plan)
    cancel = threading.Event()
    def interrupted(signum, frame):
        cancel.set()
        raise KeyboardInterrupt('Received signal ' + str(signum))
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        envs = environments(args)
        gpu = devices(args, envs[1])
        write(args.output / 'devices.json', gpu)
        write(args.output / 'status.json', {'status': 'running', 'pid': os.getpid(), 'run_id': plan['run_id']})
        def worker_run(worker):
            results = []
            for task in worker['tasks']:
                if cancel.is_set():
                    raise RuntimeError('Evaluation cancelled')
                results.append(run_task(task, worker, args, plan, plan_path, gpu[worker['gpu']], envs, cancel))
            return results
        results = []
        pool = ThreadPoolExecutor(max_workers=len(args.gpus))
        try:
            futures = [pool.submit(worker_run, worker) for worker in plan['workers']]
            for future in as_completed(futures):
                results.extend(future.result())
        finally:
            cancel.set()
            pool.shutdown(wait=True, cancel_futures=True)
        results.sort(key=lambda row: plan['tasks'].index(row['task']))
        success = sum(row['successful_episodes'] for row in results)
        total = sum(row['evaluated_episodes'] for row in results)
        collection_complete = all(row.get('video_quota_reached', False) for row in results)
        summary = {'complete': collection_complete if args.stop_after_video_quota else True,
                   'policy': args.policy, 'checkpoint': plan['checkpoint'],
                   'tasks': results, 'successful_episodes': success, 'evaluated_episodes': total,
                   'success_rate': None if (args.stop_after_first_success or args.stop_after_video_quota) else success / total,
                   'success_videos_collected': sum(row.get('success_videos_collected', 0) for row in results),
                   'video_quota_reached': collection_complete if args.stop_after_video_quota else None,
                   'evaluation_scope': plan['evaluation_scope'],
                   'video_capture_timing_equivalent_to_no_video': not args.success_video,
                   'evaluation_protocol': EVALUATION_PROTOCOL}
        write(args.output / 'summary.json', summary)
        write(args.output / 'status.json', {'status': 'complete' if summary['complete'] else 'incomplete',
                                          'finished_at_unix': time.time()})
        print(json.dumps(summary, indent=2))
    except BaseException as error:
        write(args.output / 'status.json', {'status': 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
              'error': str(error), 'automatic_retry': False})
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=('baseline', 'expert'), required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--robot-type', choices=('single_arm', 'dual_arm', 'all'), required=True)
    parser.add_argument('--tasks', nargs='+', help='Optional subset; defaults to every selected task')
    parser.add_argument('--gpus', type=int, nargs='+', default=[0], help='Physical NVIDIA GPU indices')
    parser.add_argument('--port-base', type=int, default=19000)
    parser.add_argument('--output', type=Path, required=True, help='New output directory; existing runs are never overwritten')
    parser.add_argument('--dexjoco-root', type=Path, default=ROOT / 'third_party/dexjoco')
    parser.add_argument('--policy-python', default=str(ROOT / '.venv-policy/bin/python'))
    parser.add_argument('--sim-python', default=str(ROOT / '.venv-sim/bin/python'))
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--success-video', action='store_true',
                        help='Keep cached-frame success videos; default still completes every trial')
    parser.add_argument('--success-video-count', type=int, default=1,
                        help='Number of successful episode videos to keep per task')
    parser.add_argument('--stop-after-video-quota', action='store_true',
                        help='Move to the next task immediately after collecting the video quota')
    parser.add_argument('--import-success-videos', type=Path,
                        help='Previous run with the same checkpoint/protocol; verified clips count toward the quota')
    parser.add_argument('--stop-after-first-success', action='store_true',
                        help='Stop each task on its first success (demonstration collection, not a fixed-trial score)')
    parser.add_argument('--video-buffer-mib', type=int, default=512,
                        help='Per-task frame memory budget; long videos are temporally subsampled')
    parser.add_argument('--load-timeout', type=float, default=300)
    parser.add_argument('--check-only', action='store_true', help='Validate artifacts and print plan without loading a model or simulator')
    args = parser.parse_args()
    args.output = args.output.expanduser().resolve()
    args.dexjoco_root = args.dexjoco_root.expanduser().resolve()
    for field in ('policy_python', 'sim_python'):
        try:
            setattr(args, field, interpreter_path(getattr(args, field)))
        except ValueError as error:
            parser.error(str(error))
    if args.load_timeout <= 0:
        parser.error('--load-timeout must be positive')
    plan = make_plan(args)
    if args.check_only:
        print(json.dumps(plan, indent=2))
    else:
        run(args, plan)


if __name__ == '__main__':
    main()
