"""Official-weight initialization and independent arm/hand checkpoint contract."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil

from beingh_multiscale.adapter import AdapterConfig, MultiscaleFeatureAdapter, attach_adapter
from beingh_multiscale.integration import _native_config, load_state_strict, SOURCE_REVISION, WEIGHTS_REVISION
from .expert import HandExpertConfig, HandActionExpert
from .geometry import FingertipGeometry
from .joint import JointHandBranch

ARCHITECTURE = "beingh05_multiscale_separate_hand_crossattention_fk_v1"
ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean_parameter_name(name):
    return name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")


def configure_trainable_parameters(model):
    counts = {"native_action": 0, "new_modules": 0, "frozen": 0}
    for name, parameter in model.named_parameters():
        name = clean_parameter_name(name)
        new = name.startswith(("hand_branch.expert.", "action_decoder.adapter."))
        native = (name.startswith(("action_encoder.", "action_decoder.", "proprio_encoder_robot."))
                  or (name.startswith("language_model.") and any(x.endswith("_mot_gen") for x in name.split("."))))
        parameter.requires_grad_(new or native)
        counts["new_modules" if new else "native_action" if native else "frozen"] += parameter.numel()
    if not counts["native_action"] or not counts["frozen"]:
        raise ValueError("Expected native action parameters and frozen vision/language parameters")
    if hasattr(model, "hand_branch") and not counts["new_modules"]:
        raise ValueError("New hand expert is not trainable")
    return counts


def optimizer_parameter_groups(model, native_lr, new_lr):
    """FSDP use_orig_params retains parameter identities and group membership."""
    if any(not isinstance(lr, (float, int)) or not math.isfinite(lr) or lr <= 0 for lr in (native_lr, new_lr)):
        raise ValueError("Learning rates must be finite and positive")
    groups = {"native_action": [], "new_modules": []}
    seen = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in seen:
            raise ValueError("Duplicate optimizer parameter")
        seen.add(id(parameter))
        name = clean_parameter_name(name)
        new = name.startswith(("hand_branch.expert.", "action_decoder.adapter."))
        native = (name.startswith(("action_encoder.", "action_decoder.base_decoder.", "proprio_encoder_robot."))
                  or (name.startswith("language_model.") and any(x.endswith("_mot_gen") for x in name.split("."))))
        if not new and not native:
            raise ValueError(f"Unexpected trainable parameter outside the arm/hand branches: {name}")
        groups["new_modules" if new else "native_action"].append(parameter)
    if not all(groups.values()):
        raise ValueError("Both pretrained action and new module parameter groups are required")
    return [{"params": groups[key], "lr": rate, "group_name": key}
            for key, rate in (("native_action", native_lr), ("new_modules", new_lr))]


def make_architecture_manifest(config, experiment):
    descriptor = {"schema_version": 1, "architecture": ARCHITECTURE,
            "source_commit": SOURCE_REVISION, "weights_revision": WEIGHTS_REVISION,
            "weights_repo": "BeingBeyond/Being-H05-2B",
            "adapter": deepcopy(config["adapter"]), "hand_expert": deepcopy(config["hand_expert"]),
            "geometry": deepcopy(config["geometry"]),
            "native_hand_action_output_used": False,
            "native_hand_action_input": "zero_in_training_and_inference",
            "observed_hand_state": "preserved",
            "hand_initialization": "random_small_nonzero_output_weight",
            "experiment": deepcopy(experiment)}
    return descriptor


def attach_hand_model(model, descriptor, geometry_path):
    if hasattr(model, "hand_branch"):
        raise ValueError("Hand branch already attached")
    if file_hash(geometry_path) != descriptor["geometry"]["sha256"]:
        raise ValueError("Geometry asset hash mismatch")
    hand_config = HandExpertConfig.from_dict(descriptor["hand_expert"])
    if model.hidden_size != hand_config.visual_dim:
        raise ValueError("Projected visual width differs from the hand expert configuration")
    if getattr(model.config, "use_training_time_rtc", False) or getattr(model.config, "use_inference_prefix_overwrite", False):
        raise ValueError("RTC must remain disabled for this experiment")
    if getattr(model.config, "mpg_lambda", 0.) != 0:
        raise ValueError("MPG must remain inactive for this experiment")
    reference = next(model.action_decoder.parameters())
    attach_adapter(model, AdapterConfig.from_dict(descriptor["adapter"]))
    geometry = FingertipGeometry(hand_config.robot_type, geometry_path,
                                descriptor["geometry"]["length_scale_m"])
    model.hand_branch = JointHandBranch(hand_config, geometry).to(device=reference.device, dtype=reference.dtype)
    model.config.hand_expert_experiment = descriptor
    return model


def read_checkpoint_manifest(checkpoint):
    checkpoint = Path(checkpoint)
    descriptor = json.loads((checkpoint / "hand_expert_manifest.json").read_text(encoding="utf-8"))
    expected = {"schema_version": 1, "architecture": ARCHITECTURE, "source_commit": SOURCE_REVISION,
                "weights_revision": WEIGHTS_REVISION, "weights_repo": "BeingBeyond/Being-H05-2B",
                "native_hand_action_output_used": False,
                "native_hand_action_input": "zero_in_training_and_inference", "observed_hand_state": "preserved"}
    if any(descriptor.get(k) != v for k, v in expected.items()):
        raise ValueError("Checkpoint is not this independent arm/hand architecture")
    AdapterConfig.from_dict(descriptor["adapter"])
    HandExpertConfig.from_dict(descriptor["hand_expert"])
    if file_hash(checkpoint / "allegro_kinematics.json") != descriptor["geometry"]["sha256"]:
        raise ValueError("Checkpoint Allegro geometry was changed or omitted")
    return descriptor


def install_training_hooks(train_module, base_checkpoint, config, experiment, resume_checkpoint=None):
    if resume_checkpoint is not None:
        raise ValueError("This entry starts from official weights; optimizer resume is not enabled")
    if getattr(train_module, "_hand_hooks_installed", False):
        raise ValueError("Hand hooks already installed")
    base_checkpoint = Path(base_checkpoint).resolve()
    geometry_path = ROOT / config["geometry"]["asset"]
    descriptor = make_architecture_manifest(config, experiment)
    native_class = train_module.BeingH
    original_load = train_module.FSDPCheckpoint.try_load_ckpt
    original_save = train_module.FSDPCheckpoint.fsdp_save_ckpt

    def construct(language, vision, connector, runtime_config, **kwargs):
        return native_class(language, vision, connector,
                            _native_config(base_checkpoint, language, vision), **kwargs)

    def freeze(model, training_args, mllm_layer_names, num_old_tokens, logger):
        logger.info("Independent arm/hand trainable selection: %s", configure_trainable_parameters(model))

    def load(resume_from, logger, model):
        # Restore official tensors before randomly initializing new modules.
        model = original_load(resume_from, logger, model)
        attach_hand_model(model, descriptor, geometry_path)
        logger.info("Official weights loaded before new module initialization: %s", configure_trainable_parameters(model))
        return model

    def save(*args, **kwargs):
        import torch.distributed as dist
        descriptor["training_steps"] = int(kwargs["train_steps"])
        descriptor["experiment"]["training_started"] = True
        descriptor["experiment"]["validation_scope"] = "trained_checkpoint"
        original_save(*args, **kwargs)
        if dist.get_rank() == 0:
            output = Path(kwargs["ckpt_dir"]) / f'{int(kwargs["train_steps"]):07d}'
            shutil.copyfile(geometry_path, output / "allegro_kinematics.json")
            (output / "hand_expert_manifest.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
            contract_path = output / "dexjoco_contract.json"
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            contract.update(training_robot_type=config["robot_type"], mixed_arm_training=False,
                            model_architecture=ARCHITECTURE)
            contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
        dist.barrier()

    from BeingH.train import fsdp_utils
    # Keep JointHandBranch plain: helper/geometry methods are called directly.
    # Only its actual neural expert is its own FSDP unit, invoked via forward.
    fsdp_utils.FSDP_WRAPPER_CLASSES.update({HandActionExpert, MultiscaleFeatureAdapter})
    train_module.BeingH = construct
    train_module.apply_model_freezing = freeze
    train_module.FSDPCheckpoint.try_load_ckpt = staticmethod(load)
    train_module.FSDPCheckpoint.fsdp_save_ckpt = staticmethod(save)
    train_module.build_hand_optimizer_groups = lambda model, native_lr: optimizer_parameter_groups(
        model, native_lr, config["training"]["new_module_learning_rate"])
    train_module._hand_hooks_installed = True


def load_experiment_checkpoint(checkpoint, *, device="cpu", dtype=None):
    """Restore trained full weights + verified geometry; return native packed-input API."""
    import torch
    from BeingH.model import Qwen3Config, Qwen3ForCausalLM
    from BeingH.model.beingvla import BeingH
    from BeingH.model.layers import InternVLConnector
    from BeingH.model.vit_model.internvit_navit import InternVisionConfig, InternVisionModel
    checkpoint = Path(checkpoint).resolve()
    descriptor = read_checkpoint_manifest(checkpoint)
    config = _native_config(checkpoint)
    if getattr(config, "hand_expert_experiment", None) != descriptor:
        raise ValueError("Checkpoint config and independent architecture manifest disagree")
    llm_dict = config.llm_config.to_dict()
    if llm_dict.get("layer_module") != "Qwen3MoTDecoderLayer":
        raise ValueError("Only the pinned Qwen3 MoT Being-H model is supported")
    llm = Qwen3Config.from_dict(llm_dict)
    llm.expert_config = Qwen3Config.from_dict(llm_dict["expert_config"])
    llm._attn_implementation = "flash_attention_2" if str(device).startswith("cuda") else "eager"
    vit = InternVisionConfig.from_dict(config.vit_config.to_dict())
    language, vision = Qwen3ForCausalLM(llm), InternVisionModel(vit)
    connector = InternVLConnector(llm_hidden_size=llm.hidden_size, vit_hidden_size=vit.hidden_size,
                                 downsample_ratio=config.downsample_ratio)
    config.llm_config, config.vit_config = llm, vit
    model = BeingH(language, vision, connector, config, use_flash_attn=str(device).startswith("cuda"))
    attach_hand_model(model, descriptor, checkpoint / "allegro_kinematics.json")
    load_state_strict(model, checkpoint)
    return model.to(device=device, dtype=dtype or torch.float32).eval()
