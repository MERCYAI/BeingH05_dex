"""CPU-only checks for the published source, training split, and reported counts."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '.venv-policy', '.venv-sim', 'third_party', 'checkpoints', 'datasets',
        'runs', 'outputs', '__pycache__', '.pytest_cache'}


def files(path=ROOT):
    for child in path.iterdir():
        if child.name in SKIP or child.is_symlink():
            continue
        if child.is_dir():
            yield from files(child)
        else:
            yield child


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def main():
    python_count = json_count = 0
    for path in files():
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
            python_count += 1
        elif path.suffix == '.json':
            json.loads(path.read_text(encoding='utf-8-sig'))
            json_count += 1
        if path.suffix in {'.safetensors', '.pt', '.pth', '.mp4', '.ckpt'}:
            raise ValueError(f'Runtime artifact in source tree: {path.relative_to(ROOT)}')
    base = read('baseline/configs/all11_rand_obj.json')
    exp = Path('experiments/hand_expert')
    single = read(exp / 'configs/single_arm.json')
    dual = read(exp / 'configs/dual_arm.json')
    assert len(single['tasks']) == 6 and len(dual['tasks']) == 5
    assert set(single['tasks']).isdisjoint(dual['tasks'])
    assert set(base['tasks']) == set(single['tasks']) | set(dual['tasks'])
    for config in (base, single, dual):
        assert config['training']['max_steps'] == 50000
        assert config['training']['save_steps'] == 5000
        assert config['source_model']['hf_repo_id'] == 'BeingBeyond/Being-H05-2B'
    for config in (single, dual):
        geometry = ROOT / exp / config['geometry']['asset']
        assert hashlib.sha256(geometry.read_bytes()).hexdigest() == config['geometry']['sha256']
        assert config['hand_expert']['robot_type'] == config['robot_type']
    result = read('results/results.json')
    with (ROOT / 'results/task_results.csv').open(encoding='utf-8', newline='') as stream:
        rows = {row['task_id']: row for row in csv.DictReader(stream)}
    assert set(rows) == set(base['tasks'])
    for task in result['tasks']:
        row = rows[task['task_id']]
        assert row['arm_type'] == task['arm_type']
        assert int(row['episodes_per_model']) == result['episodes_per_task_per_model'] == 50
        for model in ('baseline', 'expert'):
            count = task[model + '_successes']
            assert int(row[model + '_successes']) == count
            assert float(row[model + '_success_rate_percent']) == task[model + '_percent'] == count * 2
    for group, values in result['aggregates'].items():
        tasks = [task for task in result['tasks'] if group == 'overall' or task['arm_type'] == group]
        assert len(tasks) == values['tasks']
        assert values['episodes_per_model'] == 50 * len(tasks)
        for model in ('baseline', 'expert'):
            count = sum(task[model + '_successes'] for task in tasks)
            assert count == values[model + '_successes']
            assert math.isclose(count / (50 * len(tasks)) * 100, values[model + '_percent'])
    for args in [
        ['baseline/train.py', '--verify-only'],
        ['experiments/hand_expert/train.py', '--config', 'experiments/hand_expert/configs/single_arm.json', '--verify-only'],
        ['experiments/hand_expert/train.py', '--config', 'experiments/hand_expert/configs/dual_arm.json', '--verify-only'],
    ]:
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    print(f'PASS: {python_count} Python files, {json_count} JSON files, three fresh-training configs, 11-task result accounting')


if __name__ == '__main__':
    main()
