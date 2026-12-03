"""FSDP wrapping for the actual modules in the pinned Being-H05 Qwen3 model.

Install before train.main(). This changes optimizer shard layout; full-state
resume must use the same policy as the checkpoint that created those shards.
The caller still controls activation checkpointing through the training CLI.
"""
import logging

POLICY_ID = "dexjoco_qwen3mot_layerwise_fsdp_v1"


def install_fsdp_policy(train_module):
    """Extend upstream FSDP/activation policies without editing its source."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from BeingH.model.llm.qwen3_navit import Qwen3MoTDecoderLayer
    from BeingH.model.vit_model.internvit_navit import InternVisionModel
    from BeingH.train import fsdp_utils

    existing = getattr(train_module, "_dexjoco_fsdp_policy_id", None)
    if existing is not None:
        if existing != POLICY_ID:
            raise ValueError(f"A different DexJoCo FSDP policy is installed: {existing}")
        return POLICY_ID

    # upstream fsdp_wrapper reads this module-level set at call time. Its
    # legacy InternVisionModel class is a different type from the actual NaViT
    # model. The frozen ViT needs one FSDP unit, not 24 unnecessary layer units.
    fsdp_utils.FSDP_WRAPPER_CLASSES.update({Qwen3MoTDecoderLayer, InternVisionModel})
    original_wrap = train_module.fsdp_wrapper
    original_checkpoint_check = train_module.grad_checkpoint_check_fn

    def checkpoint_check(module):
        if isinstance(module, Qwen3MoTDecoderLayer):
            return any(parameter.requires_grad for parameter in module.parameters())
        return original_checkpoint_check(module)

    def wrap(model, fsdp_config):
        language = model.language_model
        layers = language.model.layers
        expected = int(language.config.num_hidden_layers)
        if (language.config.layer_module != "Qwen3MoTDecoderLayer" or len(layers) != expected
                or not layers or not all(type(layer) is Qwen3MoTDecoderLayer for layer in layers)):
            raise ValueError("Layerwise policy requires the pinned Qwen3MoT decoder layer stack")
        vision = model.vit_model
        if type(vision) is not InternVisionModel:
            raise ValueError("Layerwise policy requires the actual internvit_navit.InternVisionModel")
        frozen_vision = not any(parameter.requires_grad for parameter in vision.parameters())
        if frozen_vision:
            # upstream enables this even though frozen ViT activations need no
            # backward graph. Do not invoke its internal reentrant checkpoint.
            vision.gradient_checkpointing = False
            vision.encoder.gradient_checkpointing = False

        wrapped = original_wrap(model, fsdp_config)
        wrapped_layers = wrapped.module.language_model.model.layers
        if len(wrapped_layers) != expected or not all(
                isinstance(layer, FSDP) and isinstance(layer.module, Qwen3MoTDecoderLayer)
                for layer in wrapped_layers):
            raise RuntimeError("Qwen3MoT layers were not individually wrapped with FSDP")
        wrapped_vision = wrapped.module.vit_model
        if not isinstance(wrapped_vision, FSDP) or not isinstance(wrapped_vision.module, InternVisionModel):
            raise RuntimeError("Actual NaViT model was not wrapped as its own FSDP unit")
        summary = {"policy_id": POLICY_ID, "qwen_layer_units": len(wrapped_layers),
            "vision_units": 1, "vision_frozen": frozen_vision,
            "total_fsdp_units": sum(isinstance(module, FSDP) for module in wrapped.modules()),
            "qwen_activation_checkpointing": "controlled by use_gradient_checkpoint; NO_REENTRANT",
            "full_state_resume_requires_same_fsdp_policy": True}
        wrapped._dexjoco_fsdp_policy_summary = summary
        logging.getLogger(__name__).info("DexJoCo FSDP layout: %s", summary)
        return wrapped

    train_module.fsdp_wrapper = wrap
    train_module.grad_checkpoint_check_fn = checkpoint_check
    train_module._dexjoco_fsdp_policy_id = POLICY_ID
    return POLICY_ID
