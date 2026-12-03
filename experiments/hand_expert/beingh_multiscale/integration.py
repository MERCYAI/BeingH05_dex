"""Process-local native model integration and strict checkpoint loading.

No upstream files or running interpreters are modified. Importing this module
does not construct a model. The default entrypoint never imports this module.
"""
from dataclasses import asdict
import json
from pathlib import Path

from .adapter import AdapterConfig, AdaptedActionDecoder, MultiscaleFeatureAdapter, attach_adapter

ARCHITECTURE = "beingh05_native_multiscale_predecoder_v1"
SOURCE_REVISION = "27ec67b84ac6c8e55f95408205e1ad7ba8bec253"
WEIGHTS_REVISION = "bb31ffcf7d67a8d5ec82d715d5e1678581ef6374"


def configure_trainable_parameters(model):
    """Train native action stream and adapter; freeze all VLM/MPG parameters."""
    counts = {"native_action": 0, "adapter": 0, "frozen": 0}
    for name, parameter in model.named_parameters():
        action_stream = (name.startswith("language_model.") and
                         any(part.endswith("_mot_gen") for part in name.split(".")))
        action_io = name.startswith(("action_encoder.", "action_decoder.", "proprio_encoder_robot."))
        trainable = action_stream or action_io
        parameter.requires_grad_(trainable)
        category = ("adapter" if name.startswith("action_decoder.adapter.") else "native_action") if trainable else "frozen"
        counts[category] += parameter.numel()
    if not counts["native_action"] or not counts["frozen"]:
        raise ValueError("Expected both the native action stream and frozen VLM parameters")
    if isinstance(model.action_decoder, AdaptedActionDecoder) and not counts["adapter"]:
        raise ValueError("Adapter parameters were not included in training")
    return counts


def architecture_manifest(adapter_config, base_checkpoint, experiment=None):
    return {"schema_version": 1, "architecture": ARCHITECTURE,
            "official_source_revision": SOURCE_REVISION,
            "official_weights_repo": "BeingBeyond/Being-H05-2B",
            "official_weights_revision": WEIGHTS_REVISION,
            "source_base_checkpoint": str(Path(base_checkpoint).resolve()),
            "adapter": asdict(adapter_config),
            "native_action_decoder_retained": True,
            "gen_action_type": "prop_hidden",
            "flow_and_noise": "unchanged_native",
            "initialization": "zero_residual_projection",
            "trainable": "native_action_stream_and_io_plus_adapter",
            "experiment": experiment or {}}


def read_checkpoint_manifest(checkpoint, expected_adapter=None):
    path = Path(checkpoint) / "multiscale_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (manifest.get("architecture") != ARCHITECTURE or manifest.get("schema_version") != 1
            or manifest.get("official_source_revision") != SOURCE_REVISION
            or manifest.get("official_weights_revision") != WEIGHTS_REVISION):
        raise ValueError("Checkpoint architecture or official provenance does not match this experiment")
    config = AdapterConfig(**manifest["adapter"])
    if expected_adapter is not None and config != expected_adapter:
        raise ValueError("Checkpoint adapter configuration mismatch")
    return manifest, config


def load_state_strict(model, checkpoint):
    from safetensors import safe_open
    state = {}
    files = sorted(Path(checkpoint).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors model weights in {checkpoint}")
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in state:
                    raise ValueError(f"Duplicate model tensor: {key}")
                state[key] = handle.get_tensor(key)
    model.load_state_dict(state, strict=True)
    return len(state)


def _native_config(checkpoint, language=None, vision=None):
    from BeingH.model.beingvla import BeingHConfig
    config = BeingHConfig.from_pretrained(str(checkpoint), local_files_only=True)
    expert = config.llm_config.expert_config
    expert_width = expert.get("hidden_size") if isinstance(expert, dict) else expert.hidden_size
    if (not config.use_expert or not config.use_flow_matching
            or config.action_chunk_length != 16 or expert_width != 1024):
        raise ValueError("Requires native Being-H05-2B flow-matching action expert, H16/D1024")
    # This is the dataset token-placement convention, not an expert/head change.
    # Preserve all released noise, MPG, mask, attention and Euler defaults.
    config.gen_action_type = "prop_hidden"
    if language is not None:
        config.llm_config = language.config
    if vision is not None:
        config.vit_config = vision.config
    return config


def install_training_hooks(train_module, base_checkpoint, adapter_config, manifest,
                           resume_checkpoint=None):
    """Install AFTER base loader/save contract and BEFORE train.main()."""
    if resume_checkpoint is not None:
        raise ValueError("Optimizer resume is not enabled for this first experiment entry")
    if getattr(train_module, "_multiscale_hooks_installed", False):
        raise RuntimeError("Multiscale hooks already installed")
    base_checkpoint = Path(base_checkpoint).resolve()
    native_class = train_module.BeingH
    original_load = train_module.FSDPCheckpoint.try_load_ckpt
    original_save = train_module.FSDPCheckpoint.fsdp_save_ckpt
    descriptor = architecture_manifest(adapter_config, base_checkpoint, manifest)

    def build_native(language, vision, connector, runtime_config, **kwargs):
        # Baseline runtime synthesizes a config from CLI defaults. Reuse only
        # its component objects and obtain native algorithm settings from HF.
        config = _native_config(base_checkpoint, language, vision)
        return native_class(language, vision, connector, config, **kwargs)

    def freeze(model, training_args, mllm_layer_names, num_old_tokens, logger):
        logger.info("Native action-only parameter selection: %s", configure_trainable_parameters(model))

    def load(resume_from, logger, model):
        # Load official key names first; adding wrapper changes decoder keys.
        model = original_load(resume_from, logger, model)
        attach_adapter(model, adapter_config)
        model.config.multiscale_feature_adapter = descriptor
        counts = configure_trainable_parameters(model)
        logger.info("Installed %s with parameter groups %s", ARCHITECTURE, counts)
        return model

    def save(*args, **kwargs):
        import torch.distributed as dist
        descriptor["experiment"]["training_started"] = True
        descriptor["experiment"]["validation_scope"] = "trained_checkpoint"
        descriptor["training_steps"] = int(kwargs["train_steps"])
        original_save(*args, **kwargs)
        if dist.get_rank() == 0:
            output = Path(kwargs["ckpt_dir"]) / f'{int(kwargs["train_steps"]):07d}'
            saved = dict(descriptor, training_steps=int(kwargs["train_steps"]))
            (output / "multiscale_manifest.json").write_text(
                json.dumps(saved, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            # The reused schema-v2 contract calls every multi-task model
            # "mixed". Keep that schema compatible and state the actual layout.
            contract_path = output / "dexjoco_contract.json"
            if contract_path.is_file():
                contract = json.loads(contract_path.read_text(encoding="utf-8"))
                contract["training_robot_type"] = manifest["robot_type"]
                contract["mixed_arm_training"] = False
                contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
        dist.barrier()

    from BeingH.train import fsdp_utils
    # Native FSDP uses use_orig_params=True, allowing frozen VLM and trained
    # action parameters inside the same Qwen3MoT block.
    fsdp_utils.FSDP_WRAPPER_CLASSES.add(MultiscaleFeatureAdapter)
    train_module.BeingH = build_native
    train_module.apply_model_freezing = freeze
    train_module.FSDPCheckpoint.try_load_ckpt = staticmethod(load)
    train_module.FSDPCheckpoint.fsdp_save_ckpt = staticmethod(save)
    train_module._multiscale_hooks_installed = True


def load_experiment_checkpoint(checkpoint, *, device="cpu", dtype=None):
    """Load trained experiment weights for native forward/get_action.

    Caller supplies normal Being-H packed inputs and its dataset normalization.
    This is not a raw-simulator policy wrapper. Uses the checkpoint's config and
    full weights; the official base weights are not required at inference.
    """
    import torch
    from BeingH.model import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
    from BeingH.model.beingvla import BeingH
    from BeingH.model.layers import InternVLConnector
    from BeingH.model.vit_model.internvit_navit import InternVisionConfig, InternVisionModel
    checkpoint = Path(checkpoint).resolve()
    manifest, adapter_config = read_checkpoint_manifest(checkpoint)
    config = _native_config(checkpoint)
    embedded = getattr(config, "multiscale_feature_adapter", {})
    if embedded.get("architecture") != manifest["architecture"] or embedded.get("adapter") != manifest["adapter"]:
        raise ValueError("config.json and multiscale_manifest.json disagree")
    llm_dict = config.llm_config.to_dict()
    hint = str(llm_dict.get("layer_module", "")) + str(llm_dict.get("architectures", ""))
    Config, Model = (Qwen3Config, Qwen3ForCausalLM) if "Qwen3" in hint else (Qwen2Config, Qwen2ForCausalLM)
    llm_config = Config.from_dict(llm_dict)
    llm_config.expert_config = Config.from_dict(llm_dict["expert_config"])
    llm_config._attn_implementation = "flash_attention_2" if str(device).startswith("cuda") else "eager"
    vit_config = InternVisionConfig.from_dict(config.vit_config.to_dict())
    language, vision = Model(llm_config), InternVisionModel(vit_config)
    connector = InternVLConnector(llm_hidden_size=llm_config.hidden_size,
                                 vit_hidden_size=vit_config.hidden_size, downsample_ratio=config.downsample_ratio)
    config.llm_config, config.vit_config = llm_config, vit_config
    model = BeingH(language, vision, connector, config,
                   use_flash_attn=str(device).startswith("cuda"))
    attach_adapter(model, adapter_config)
    load_state_strict(model, checkpoint)
    return model.to(device=device, dtype=dtype or torch.float32).eval()
