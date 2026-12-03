"""Read converted episode tables while preserving original LeRobot v3 videos.

The converter creates one symlink per episode/camera to the original shared
MP4. Camera timestamps include that episode's offset in that MP4. Offsets can
differ between cameras, so the upstream loader's single timestamp column must
not be used for these videos. Non-video sampling/normalization is unchanged.
"""
import json
from pathlib import Path
import numpy as np

from BeingH.dataset.datasets.vla_dataset import LeRobotIterableDataset, merge_statistics
from .video import get_frames_pyav

FORMAT = "dexjoco_beingh_v21_shared_video_v1"


def convert_rgb(image):
    """Top-level callable so DataLoader workers can pickle the transform."""
    return image.convert("RGB")


def build_dexjoco_image_transform(is_train=False, color_jitter=False, image_size=224):
    """Keep the full camera view, with optional mild training-only color noise.

    The upstream default silently ignores its use_color_jitter switch. Keep
    this explicit pipeline identical for training and inference geometry.
    """
    from torchvision import transforms as T
    if image_size != 224:
        raise ValueError("This DexJoCo image contract requires 224x224 inputs")
    transforms = [T.Lambda(convert_rgb), T.Resize(
        (image_size, image_size), interpolation=T.InterpolationMode.BILINEAR,
        antialias=True)]
    if is_train and color_jitter:
        transforms.append(T.ColorJitter(brightness=0.10, contrast=0.10,
                                        saturation=0.10, hue=0.02))
    transforms.extend([T.ToTensor(), T.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    return T.Compose(transforms)


class DexJoCoLeRobotIterableDataset(LeRobotIterableDataset):
    def __init__(self, *args, **kwargs):
        args = list(args)
        if "vit_transform_args" in kwargs:
            transform_args = dict(kwargs["vit_transform_args"])
            kwargs["vit_transform_args"] = transform_args
        elif len(args) >= 5:
            transform_args = dict(args[4])
            args[4] = transform_args
        else:
            raise ValueError("vit_transform_args must be supplied")
        color_jitter = transform_args.pop("dexjoco_color_jitter", False)
        if not isinstance(color_jitter, bool):
            raise ValueError("dexjoco_color_jitter must be a boolean")
        paths = kwargs.get("dataset_path_list")
        if paths is None and len(args) >= 3:
            paths = args[2]
        if paths is None:
            raise ValueError("dataset_path_list must be supplied")
        for path in paths:
            manifest = Path(path) / "meta" / "conversion.json"
            data = json.loads(manifest.read_text())
            if data.get("format") != FORMAT or data.get("complete") is not True:
                raise ValueError(f"Missing or incomplete DexJoCo conversion: {path}")
        super().__init__(*args, **kwargs)
        self.vit_transform = build_dexjoco_image_transform(
            is_train=self.is_train, color_jitter=color_jitter,
            image_size=self.force_image_size)
        self.dexjoco_image_transform_config = {
            "geometry": "rgb_full_frame_resize_bilinear_224_v1",
            "normalization": "imagenet", "is_train": bool(self.is_train),
            "color_jitter": bool(self.is_train and color_jitter),
            "brightness": 0.10, "contrast": 0.10, "saturation": 0.10, "hue": 0.02,
        }
        if self.logger is not None:
            self.logger.info("DexJoCo image transform: %s", self.dexjoco_image_transform_config)
        # Upstream merges every dataset's statistics even with stats_level=task.
        # Rebind each task to its own measured statistics before any sampling.
        # This also prevents single/dual-arm mixtures from sharing hand moments.
        self.hand_action_bounds = {}
        for path in paths:
            root = Path(path)
            name = root.name
            config = self.data_configs[name]
            raw_stats = json.loads((root / "meta/stats.json").read_text())
            statistics = merge_statistics([raw_stats], [config], [1])
            original_infos = self.info_metas
            try:
                self.info_metas = {str(root): json.loads((root / "meta/info.json").read_text())}
                metadata, fps = self._create_dataset_specific_metadata(config, statistics)
            finally:
                self.info_metas = original_infos
            self.dataset_metadatas[name] = metadata
            self.dataset_fps[name] = fps
            transform = config.get_transforms()
            transform.set_metadata(metadata)
            self.transforms[name] = transform
            from beingh_hand_expert.metadata import hand_bounds_from_metadata
            kind = "dual_arm" if "action.left_hand_primary" in config.UNIFIED_MAPPING else "single_arm"
            self.hand_action_bounds[name] = hand_bounds_from_metadata(metadata, kind)

    def hand_geometry_metadata(self, sub_dataset_name):
        # Return the statistics of THIS sample's task, never merged statistics.
        return {key: value.clone() for key, value in self.hand_action_bounds[sub_dataset_name].items()}

    def _extract_and_sample_step(self, df, base_index, file_path,
                                 modality_defs, sampling_indices, fps=30):
        non_video = {key: value for key, value in modality_defs.items() if not key.startswith("video.")}
        data = super()._extract_and_sample_step(
            df, base_index, file_path, non_video, sampling_indices, fps)
        for key, definition in modality_defs.items():
            if not key.startswith("video."):
                continue
            camera = key.split(".", 1)[1]
            timestamp_key = "video_timestamp." + camera
            if timestamp_key not in df:
                raise ValueError(f"Missing camera-specific timestamps {timestamp_key} in {file_path}")
            indices = np.clip(base_index + np.asarray(sampling_indices.get(key, [0])), 0, len(df) - 1)
            timestamps = df[timestamp_key].iloc[indices].to_numpy()
            episode_index = int(Path(file_path).stem.split("_")[-1])
            dataset_root = Path(file_path).parent.parent.parent
            video_path = dataset_root / self.video_path_template.format(
                episode_chunk=episode_index // self.chunk_size,
                episode_index=episode_index, video_key=definition.source_column)
            data[key] = get_frames_pyav(video_path, timestamps)
        return data
