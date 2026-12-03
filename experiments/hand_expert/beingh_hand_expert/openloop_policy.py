"""Native observation wrapper with the independent hand checkpoint loader."""
from pathlib import Path
import torch

from BeingH.inference.beingh_policy import BeingHPolicy
from BeingH.utils.schema import EmbodimentTag
from configs.data_config import DATA_CONFIG_MAP
from dexjoco_beingh.contract import EMBODIMENT_TAG, INSTRUCTION_TEMPLATE, layout
from dexjoco_training.dataset import build_dexjoco_image_transform
from .integration import load_experiment_checkpoint


class OpenLoopHandPolicy(BeingHPolicy):
    def __init__(self, checkpoint, task, device="cuda:0"):
        # Reuse the native packing/normalization methods without constructing a
        # second baseline model or trying to load hand weights into its decoder.
        self.device = torch.device(device)
        self.model_path = str(Path(checkpoint).resolve())
        self.data_config_name = layout("single_arm")["data_config"]
        self.prop_pos = "front"
        self.action_attn_mode = "causal"
        self.use_fixed_view = False
        self.max_view_num = -1
        self.dataset_name = "dexjoco"
        self.metadata_variant = "rand_obj__" + task
        self.stats_selection_mode = "task"
        self.instruction_template = INSTRUCTION_TEMPLATE
        self.enable_rtc = False
        self.embodiment_tag = EmbodimentTag(EMBODIMENT_TAG)
        self.data_config = DATA_CONFIG_MAP[self.data_config_name](
            embodiment_tag=self.embodiment_tag, use_fixed_view=False,
            max_view_num=-1, obs_indices=[0], action_indices=list(range(16)))
        self.unified_mapping = self.data_config.UNIFIED_MAPPING
        self._modality_transform = self.data_config.get_transforms()
        self._modality_transform.eval()
        self.language_key = self.data_config.LANGUAGE_KEYS[0]
        self.num_images = len(self.data_config.VIDEO_KEYS)
        self.model = load_experiment_checkpoint(
            checkpoint, device=device, dtype=torch.bfloat16)
        self.model.requires_grad_(False)
        self.model.eval()
        if (self.model.hand_branch.config.robot_type != "single_arm"
                or self.model.config.use_training_time_rtc
                or self.model.config.use_inference_prefix_overwrite
                or self.model.config.mpg_lambda != 0):
            raise ValueError("Expected the single-arm checkpoint with RTC/MPG inactive")
        self.action_chunk_length = self.model.config.action_chunk_length
        if self.action_chunk_length != 16:
            raise ValueError("The fixed probe protocol requires H16")
        patch_size = self.model.config.vit_config.patch_size
        self.num_image_token = self.model.num_image_token = int(
            (self.model.config.force_image_size // patch_size) ** 2 * 0.5 ** 2)
        self.gen_action_type = self.model.config.gen_action_type
        self.action_token_num = self.action_chunk_length
        self._apply_flow_matching_overrides(4)
        self._setup_rtc()
        self._setup_tokenizer()
        self.image_transform = build_dexjoco_image_transform(
            is_train=False, image_size=self.model.config.force_image_size)
        self._load_metadata(Path(self.model_path))
        if self.stats_source != "variant:" + self.metadata_variant:
            raise ValueError("Exact task-specific normalization was not selected")
