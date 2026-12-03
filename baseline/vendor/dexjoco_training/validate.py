"""Validate converted episode boundaries and real AV1 decoding without training."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .converter import FORMAT, json_write


def check_entry(entry, decode):
    root = Path(entry["path"])
    info = json.loads((root / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines()]
    offsets = {r["episode_index"]: r["cameras"] for r in json.loads((root / "meta/video_offsets.json").read_text())}
    if len(episodes) != entry["episodes"] or sum(e["length"] for e in episodes) != entry["frames"]:
        raise ValueError("Episode counts differ from conversion manifest")
    selected = sorted(set([0, len(episodes) // 2, len(episodes) - 1]))
    checks = []
    for position in selected:
        episode = episodes[position]
        index = episode["episode_index"]
        frame = pq.read_table(root / info["data_path"].format(episode_chunk=index // 1000, episode_index=index)).to_pandas()
        if len(frame) != episode["length"] or not (frame["episode_index"] == index).all():
            raise ValueError("Cross-episode contamination in converted table")
        sample_indices = [0, len(frame) // 2, len(frame) - 1]
        for camera in entry["cameras"]:
            column = "video_timestamp." + camera
            actual = frame[column].to_numpy()
            expected = frame["timestamp"].to_numpy(dtype=np.float64) + float(offsets[index][camera]["start"])
            np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-8)
            video = root / info["video_path"].format(video_key="observation.images." + camera,
                                                     episode_chunk=index // 1000, episode_index=index)
            if not video.is_file():
                raise FileNotFoundError(video)
            item = {"episode": index, "camera": camera, "sample_timestamps": actual[sample_indices].tolist()}
            if decode:
                from .video import get_frames_pyav
                frames = get_frames_pyav(str(video), actual[sample_indices])
                frames = np.asarray(frames)
                if frames.ndim != 4 or frames.shape[0] != 3 or frames.shape[-1] != 3 or not np.isfinite(frames).all():
                    raise ValueError(f"Unexpected decoded frames {frames.shape}")
                if any(image.std() == 0 for image in frames):
                    raise ValueError("Decoded constant/blank video frame")
                item["decoded_shape"] = list(frames.shape)
            checks.append(item)
    return {"task": entry["task"], "regime": entry["regime"], "passed": True,
            "episodes": entry["episodes"], "frames": entry["frames"], "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decode", action="store_true", help="Decode first/middle/last frames from first/middle/last episodes via exact-timestamp PyAV decoder")
    parser.add_argument("--task")
    parser.add_argument("--regime", choices=("rand_obj", "rand_full"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("format") != FORMAT or manifest.get("complete") is not True:
        raise ValueError("Conversion manifest is incomplete or has wrong format")
    entries = [e for e in manifest["datasets"] if (not args.task or e["task"] == args.task)
               and (not args.regime or e["regime"] == args.regime)]
    if not entries:
        raise ValueError("No datasets match selection")
    results = []
    for entry in entries:
        result = check_entry(entry, args.decode)
        results.append(result)
        print(f"{entry['regime']}/{entry['task']}: verified offsets" + (" and decoded video" if args.decode else ""), flush=True)
        json_write(args.output, {"complete": len(results) == len(entries), "passed": True,
                   "decoded": args.decode, "results": results})


if __name__ == "__main__":
    main()
