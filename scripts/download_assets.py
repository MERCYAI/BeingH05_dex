"""Download pinned official weights or only the 11-task rand_obj training data."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'weights': ('BeingBeyond/Being-H05-2B', 'bb31ffcf7d67a8d5ec82d715d5e1678581ef6374'),
    'dataset': ('DexJoCo/DexJoCo-Datasets-LeRobot', '5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asset', choices=tuple(SOURCES))
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    repo, revision = SOURCES[args.asset]
    default = 'checkpoints/Being-H05-2B' if args.asset == 'weights' else 'datasets/DexJoCo-Datasets-LeRobot'
    destination = (args.destination or ROOT / default).resolve()
    manifest = json.loads((ROOT / 'configs/base_weights_manifest.json').read_text())
    patterns = [x['file'] for x in manifest['files']] if args.asset == 'weights' else ['dexjoco_lerobot_datasets/**']
    print(json.dumps({'repo': repo, 'revision': revision, 'destination': str(destination),
                      'allow_patterns': patterns, 'download': not args.dry_run}, indent=2))
    if args.dry_run:
        return
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, repo_type='model' if args.asset == 'weights' else 'dataset',
                      revision=revision, local_dir=destination, allow_patterns=patterns)
    if args.asset == 'weights':
        for item in manifest['files']:
            path = destination / item['file']
            if path.stat().st_size != item['bytes']:
                raise ValueError(f'Wrong file size: {path.name}')
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024**2), b''):
                    digest.update(block)
            if digest.hexdigest() != item['sha256']:
                raise ValueError(f'Wrong SHA-256: {path.name}')
    (destination / 'download_source.json').write_text(json.dumps(
        {'repo_id': repo, 'revision': revision, 'allow_patterns': patterns}, indent=2) + '\n')


if __name__ == '__main__':
    main()
