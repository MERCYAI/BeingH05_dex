"""Fetch pinned simulator and pure-PyTorch rotation dependencies; never train."""
import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'dexjoco': ('https://github.com/brave-eai/dexjoco.git',
                '8d23b0fab23b17a58c4b55f3942e17013aaf8267'),
    'pytorch3d': ('https://github.com/facebookresearch/pytorch3d.git',
                  'f34104cf6ebefacd7b7e07955ee7aaa823e616ac'),
}


def git(path, *args):
    return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()


def checkout(name, parent):
    url, revision = SOURCES[name]
    path = parent / name
    if path.exists():
        if not (path / '.git').exists() or git(path, 'rev-parse', 'HEAD') != revision:
            raise RuntimeError(f'{path} is not the pinned checkout; choose another --destination')
        if git(path, 'status', '--porcelain', '--untracked-files=no'):
            raise RuntimeError(f'{path} has tracked modifications; leave it untouched')
    else:
        parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--filter=blob:none', '--no-checkout', url, str(path)], check=True)
        subprocess.run(['git', '-C', str(path), 'checkout', '--detach', revision], check=True)
    print(f'{name}: {revision} at {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=ROOT / 'third_party')
    parser.add_argument('--only', choices=tuple(SOURCES))
    args = parser.parse_args()
    for name in ([args.only] if args.only else SOURCES):
        checkout(name, args.destination.resolve())


if __name__ == '__main__':
    main()
