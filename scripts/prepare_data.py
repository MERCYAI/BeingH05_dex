"""Convert official rand_obj LeRobot v3 data to the training reader's v2.1 layout."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'datasets/DexJoCo-Datasets-LeRobot')
    default_output = Path(os.environ.get('DEXJOCO_DATA_ROOT', 'datasets/beingh_v21')).expanduser()
    if not default_output.is_absolute():
        default_output = ROOT / default_output
    parser.add_argument('--output', type=Path, default=default_output,
                        help='Converted data root (default: DEXJOCO_DATA_ROOT or datasets/beingh_v21)')
    parser.add_argument('--dexjoco-repo', type=Path, default=ROOT / 'third_party/dexjoco')
    parser.add_argument('--link-mode', choices=['symlink', 'hardlink'], default='symlink')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    vendor = ROOT / 'baseline/vendor'
    command = [sys.executable, '-m', 'dexjoco_training.converter',
               '--source', str(args.source.resolve()), '--output', str(args.output.resolve()),
               '--dexjoco-repo', str(args.dexjoco_repo.resolve()), '--regimes', 'rand_obj',
               '--source-revision', '5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3',
               '--link-mode', args.link_mode]
    print(subprocess.list2cmdline(command), flush=True)
    if not args.dry_run:
        env = dict(os.environ, PYTHONPATH=str(vendor) + os.pathsep + os.environ.get('PYTHONPATH', ''))
        subprocess.run(command, env=env, check=True)


if __name__ == '__main__':
    main()
