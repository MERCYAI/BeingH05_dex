"""Prepare/check/train DexJoCo tasks with the released Being-H05 base model.

Default behavior writes configuration only. --check-data reads a real sample.
Training requires --train under torchrun; it is never started by preparation.
"""

import argparse
import copy
import hashlib
import json
import logging
import os
from pathlib import Path
import sys

from dexjoco_beingh.contract import layout, manifest_template


def select_dataset(manifest, task, regime):
    selected = [entry for entry in manifest["datasets"] if entry["task"] == task and entry["regime"] == regime]
    if len(selected) != 1:
        raise ValueError(f"Expected one converted dataset for {regime}/{task}; found {len(selected)}")
    entry = selected[0]
    path = Path(entry["path"]).resolve()
    for required in ("meta/info.json", "meta/stats.json", "meta/tasks.jsonl", "meta/episodes.jsonl"):
        if not (path / required).is_file():
            raise ValueError(f"Converted dataset is incomplete: {path / required}")
    return {**entry, "path": str(path)}


def dataset_config(entry):
    entries = entry if isinstance(entry, list) else [entry]
    return {"dexjoco": {
        "dataset_names": [Path(e["path"]).name for e in entries],
        "data_config_names": [layout(e["robot_type"])["data_config"] for e in entries],
        "embodiment_tags": ["new_embodiment"] * len(entries),
        "sampling_strategy": "trajectory" if len(entries) > 1 else "step",
        "video_backend": "dexjoco_pyav", "stats_level": "task",
        "frame_step_size": [1] * len(entries), "num_used_episodes_per_task": [-1] * len(entries),
        "num_used_episodes_per_dataset": [-1] * len(entries),
        "num_used_frames_per_dataset": [-1] * len(entries),
        "vit_transform_args": {"pad2square": False, "normalize_type": "imagenet"}, "weight": 1.0,
    }}


def register_dataset(entry):
    entries = entry if isinstance(entry, list) else [entry]
    from dexjoco_beingh.data_config import register
    from dexjoco_training.dataset import DexJoCoLeRobotIterableDataset
    from configs.dataset_info import DATASET_INFO, DATASET_REGISTRY
    register()
    DATASET_REGISTRY["dexjoco"] = DexJoCoLeRobotIterableDataset
    DATASET_INFO["dexjoco"] = {Path(e["path"]).name: {"dataset_path": e["path"],
        "embodiment": e["robot_type"], "embodiment_tag": "new_embodiment",
        "subtask": Path(e["path"]).name} for e in entries}
    return DexJoCoLeRobotIterableDataset


def build_dataset(entry, base_checkpoint, config, is_train=False):
    entries = entry if isinstance(entry, list) else [entry]
    from transformers import AutoTokenizer
    Dataset = register_dataset(entry)
    base = json.loads((base_checkpoint / "config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(str(base_checkpoint), local_files_only=True, use_fast=False)
    opts = copy.deepcopy(config["dexjoco"])
    opts.pop("weight")
    opts.pop("dataset_names")
    dataset = Dataset(
        dataset_name="dexjoco", dataset_path_list=[e["path"] for e in entries],
        tokenizer=tokenizer, template_name=base.get("template", "internlm2-chat"),
        force_image_size=base.get("force_image_size", 224),
        num_image_tokens=int((base.get("force_image_size", 224) // base["vit_config"]["patch_size"]) ** 2 * 0.5 ** 2),
        action_chunk_length=base["action_chunk_length"], gen_action_type="prop_hidden",
        max_view_num=-1, use_fixed_view=False, is_relative=False, is_train=is_train,
        local_rank=0, world_size=1, num_workers=0, logger=logging.getLogger("dataset_check"), **opts)
    if len(dataset) < 1:
        raise ValueError("Dataset has no usable samples")
    return dataset


def check_data(entry, base_checkpoint, config):
    import torch
    base = json.loads((base_checkpoint / "config.json").read_text())
    dataset = build_dataset(entry, base_checkpoint, config)
    sample = next(iter(dataset))
    for field in ("state_tensor_list", "action_tensor_list", "image_tensor_list"):
        if not sample[field] or not all(torch.isfinite(value).all().item() for value in sample[field]):
            raise ValueError(f"Invalid decoded training sample: {field}")
    expected_dim = layout(entry["robot_type"])["policy_dim"]
    if int(sample["action_mask"].sum()) != base["action_chunk_length"] * expected_dim:
        raise ValueError("Training action mask does not match adapter layout")
    return {"status": "one_real_training_sample_valid", "trained": False,
        "task": entry["task"], "regime": entry["regime"], "sample_units": len(dataset),
        "images": len(sample["image_tensor_list"]), "tokens": sample["num_tokens"],
        "state_shapes": [list(x.shape) for x in sample["state_tensor_list"]],
        "action_shapes": [list(x.shape) for x in sample["action_tensor_list"]],
        "embodiment_id": sample["embodiment_id"]}


def install_base_loader(train_module, base_checkpoint, resume_checkpoint=None):
    """Avoid unnecessary separate InternVL/Qwen downloads for post-training.

Upstream's default initializer expects a VLM plus a separate expert even when
--resume_from is a complete Being-H checkpoint. Build identical components from
that checkpoint's nested config, then strictly load its full state dictionary.
"""
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from BeingH.model import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
    from BeingH.model.beingvla import BeingHConfig
    from BeingH.model.layers import InternVLConnector
    from BeingH.model.vit_model.internvit_navit import InternVisionConfig, InternVisionModel

    class CheckpointTokenizer:
        @staticmethod
        def from_pretrained(path):
            # Match BeingHPolicy. The fast tokenizer re-adds six existing
            # tokens in this release and changes the checkpoint vocabulary.
            return AutoTokenizer.from_pretrained(path, use_fast=False, local_files_only=True)

    original_add_tokens = train_module.add_special_tokens

    def existing_checkpoint_tokens(tokenizer, model_args):
        result = original_add_tokens(tokenizer, model_args)
        expected = json.loads((base_checkpoint / "config.json").read_text())["llm_config"]["vocab_size"]
        if result[2] != 0 or len(result[0]) != expected:
            raise ValueError("Post-training must preserve the complete base checkpoint vocabulary")
        return result

    train_module.add_special_tokens = existing_checkpoint_tokens

    def components(model_args, logger):
        config = BeingHConfig.from_pretrained(str(base_checkpoint), local_files_only=True)
        llm_dict = config.llm_config.to_dict()
        hint = str(llm_dict.get("layer_module", "")) + str(llm_dict.get("architectures", ""))
        Config, Model = (Qwen3Config, Qwen3ForCausalLM) if "Qwen3" in hint else (Qwen2Config, Qwen2ForCausalLM)
        llm_config = Config.from_dict(llm_dict)
        if llm_dict.get("expert_config"):
            llm_config.expert_config = Config.from_dict(llm_dict["expert_config"])
        llm_config._attn_implementation = "flash_attention_2"
        vit_config = InternVisionConfig.from_dict(config.vit_config.to_dict())
        language = Model(llm_config)
        vision = InternVisionModel(vit_config)
        connector = InternVLConnector(llm_hidden_size=llm_config.hidden_size,
            vit_hidden_size=vit_config.hidden_size, downsample_ratio=config.downsample_ratio)
        logger.info("Initialized components from the complete Being-H base config; full weights load strictly next")
        return language, vision, connector, llm_config, vit_config, CheckpointTokenizer, []

    def strict_load(resume_from, logger, model):
        source_checkpoint = resume_checkpoint or base_checkpoint
        if Path(resume_from).resolve() != source_checkpoint:
            raise ValueError("This posttraining initializer loads only the explicitly selected base checkpoint")
        state = {}
        for path in sorted(source_checkpoint.glob("*.safetensors")):
            with safe_open(str(path), framework="pt", device="cpu") as tensors:
                for name in tensors.keys():
                    if name in state:
                        raise ValueError(f"Duplicate weight tensor: {name}")
                    state[name] = tensors.get_tensor(name)
        model.load_state_dict(state, strict=True)
        logger.info("Strictly loaded %d pretrained model tensors", len(state))
        return model

    train_module.loading_ckpt_from_pretrained = components
    train_module.FSDPCheckpoint.try_load_ckpt = staticmethod(strict_load)


def install_checkpoint_contract(train_module, entry, base_checkpoint, manifest_path):
    entries = entry if isinstance(entry, list) else [entry]
    import torch.distributed as dist
    original = train_module.FSDPCheckpoint.fsdp_save_ckpt

    def save(*args, **kwargs):
        original(*args, **kwargs)
        if dist.get_rank() == 0:
            # Upstream calls this function with keyword arguments.
            step = int(kwargs["train_steps"])
            if step <= 0:
                raise ValueError("Cannot label an untrained checkpoint as fine-tuned")
            output = Path(kwargs["ckpt_dir"]) / f"{step:07d}"
            meta = output / "dexjoco_metadata.json"
            model_config = json.loads((output / "config.json").read_text())
            horizon = model_config["action_chunk_length"]
            if len(entries) == 1:
                manifest = manifest_template(entries[0]["robot_type"], "dexjoco", horizon)
                manifest.update(training_task=entries[0]["task"], training_regime=entries[0]["regime"])
            else:
                manifest = {"schema_version": 2, "benchmark": "dexjoco",
                    "representation": "dexjoco_allegro_native_v1", "robot_type": "mixed",
                    "dataset_name": "dexjoco", "action_chunk_length": horizon,
                    "training_datasets": [{"task": e["task"], "regime": e["regime"],
                        "robot_type": e["robot_type"], "metadata_variant": Path(e["path"]).name}
                        for e in entries],
                    "layouts_by_robot_type": {kind: manifest_template(kind, "dexjoco", horizon)
                        for kind in sorted({e["robot_type"] for e in entries})}}
            manifest.update(metadata_sha256=hashlib.sha256(meta.read_bytes()).hexdigest(),
                fine_tuned_on_dexjoco=True, training_steps=step,
                fsdp_policy_id=getattr(train_module, "_dexjoco_fsdp_policy_id", "upstream_legacy"),
                source_base_checkpoint=str(base_checkpoint),
                converted_dataset_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
            (output / "dexjoco_contract.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            from dexjoco_beingh.checkpoint import validate_checkpoint
            for item in entries:
                validate_checkpoint(output, item["robot_type"], "dexjoco", Path(item["path"]).name)
        dist.barrier()

    train_module.FSDPCheckpoint.fsdp_save_ckpt = staticmethod(save)


def train_arguments(args, base_config, dataset_yaml, run_dir):
    values = {
        "mllm_path": str(args.base_checkpoint), "resume_from": str(args.resume_checkpoint or args.base_checkpoint),
        "resume_model_only": args.resume_checkpoint is None, "dataset_config_file": str(dataset_yaml),
        "output_dir": str(run_dir), "logging_dir": str(run_dir / "tensorboard"),
        "use_flow_matching": True, "use_expert": True,
        "layer_module": base_config["llm_config"]["layer_module"],
        "tie_word_embeddings": base_config["llm_config"].get("tie_word_embeddings", False),
        "llm_qk_norm": base_config["llm_config"].get("qk_norm", True),
        "connector_arch": base_config.get("connector_arch", "internvl_connector"),
        "conv_style": base_config.get("template", "internlm2-chat"), "prompt_template": "long",
        "force_image_size": base_config["force_image_size"], "down_sample_ratio": base_config["downsample_ratio"],
        "action_chunk_length": base_config["action_chunk_length"], "action_token_num": base_config["action_chunk_length"],
        "gen_action_type": "prop_hidden", "attn_mode": "causal",
        "max_view_num": -1, "use_fixed_view": False, "is_relative": False,
        "use_mpg": base_config.get("use_mpg", False), "mpg_lambda": base_config.get("mpg_lambda", 0.0),
        "mpg_num_projections": base_config.get("mpg_num_projections", 32),
        "mpg_gate_temperature": base_config.get("mpg_gate_temperature", 2.0),
        "num_inference_timesteps": base_config.get("num_inference_timesteps", 4),
        "use_training_time_rtc": False, "use_inference_prefix_overwrite": False,
        "freeze_vit": args.freeze_vit, "freeze_llm": False, "freeze_mllm": False,
        "bf16": True, "max_steps": args.max_steps, "learning_rate": args.learning_rate,
        "warmup_steps": min(2000, max(1, args.max_steps // 20)), "warmup_ratio": 0.05,
        "lr_scheduler": "cosine", "min_lr": 1e-7, "weight_decay": 1e-5,
        "num_workers": args.num_workers, "prefetch_factor": 2,
        "expected_num_tokens": args.tokens_per_batch, "max_num_tokens": args.tokens_per_batch + 512,
        "max_num_tokens_per_sample": 1536, "prefer_buffer_before": args.tokens_per_batch // 2, "max_buffer_size": 4,
        "gradient_accumulation_steps": args.gradient_accumulation,
        "use_gradient_checkpoint": args.gradient_checkpointing, "grad_checkpoint": False,
        "sharding_strategy": "FULL_SHARD", "save_steps": args.save_steps,
        "save_steps_start": 0, "save_last": False, "save_model_only": args.save_model_only,
        "save_merged_metadata": True, "logging_steps": 10, "seed": args.seed, "report_to": "none",
    }
    return [part for key, value in values.items() for part in ("--" + key, str(value))]


