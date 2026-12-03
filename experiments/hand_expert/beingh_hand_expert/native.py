"""Explicit, stateless bridge between native packed Being-H and hand flow."""
import torch
from torch.nn.utils.rnn import pad_sequence


def validate_joint_mode(model, state, *, training=False, hand_action_min=None,
                        hand_action_max=None, action_valid_mask=None):
    """Fail before entering unsupported native RTC/MPG or an incomplete batch."""
    if not model.use_flow_matching or not model.use_expert:
        raise ValueError("Independent hand branch requires native expert Flow Matching")
    if not model.mask_invalid_action_dims:
        raise ValueError("Independent hand branch requires explicit native action masks")
    if getattr(model.config, "use_training_time_rtc", False) or getattr(model.config, "use_inference_prefix_overwrite", False):
        raise ValueError("RTC is not enabled for the independent hand experiment")
    if getattr(model.config, "use_mpg", False) and getattr(model.config, "mpg_lambda", 0.0) != 0:
        raise ValueError("MPG refinement is not enabled for the independent hand experiment")
    if state is None or state.ndim != 2 or state.shape[-1] != 200 or state.shape[0] == 0:
        raise ValueError("Full observed arm and hand state [B,200] must be retained")
    if training and (hand_action_min is None or hand_action_max is None):
        raise ValueError("Every training sample needs its own hand action normalization bounds")
    if not training and state.shape[0] != 1:
        raise ValueError("Native get_action currently supports one observed sample per call")
    if action_valid_mask is None:
        raise ValueError("Explicit arm-and-hand action mask is required")


def build_visual_context_plan(visual_indexes, state_indexes, sample_lens,
                              action_indexes=None, horizon=16):
    """Validate packed CPU metadata once, before the asynchronous device copy.

    The resulting plan belongs to exactly this packed batch. It contains rows
    into the projected vision tensor, not token positions in the full sequence.
    Text-only documents are excluded; state-row order determines output order.
    """
    def cpu_long(value):
        if torch.is_tensor(value) and value.device.type != "cpu":
            raise ValueError("Visual context plans must be built from CPU metadata")
        return torch.as_tensor(value, device="cpu", dtype=torch.long)

    visual_indexes, state_indexes = cpu_long(visual_indexes), cpu_long(state_indexes)
    lengths = cpu_long(sample_lens)
    if lengths.ndim != 1 or lengths.numel() == 0 or bool((lengths < 0).any()) or int(lengths.sum()) <= 0:
        raise ValueError("sample_lens must describe nonnegative packed document lengths")
    if visual_indexes.ndim != 1:
        raise ValueError("Projected visual tokens and packed indexes are not aligned")
    if state_indexes.ndim != 1 or state_indexes.numel() == 0:
        raise ValueError("Each action sample must have one observed-state token")
    total = lengths.sum()
    for indexes in (visual_indexes, state_indexes):
        if bool(((indexes < 0) | (indexes >= total)).any()) or indexes.unique().numel() != indexes.numel():
            raise ValueError("Packed token indexes must be unique and inside document bounds")
    ends = lengths.cumsum(0)
    visual_docs = torch.bucketize(visual_indexes, ends, right=True)
    state_docs = torch.bucketize(state_indexes, ends, right=True)
    if state_docs.unique().numel() != state_docs.numel():
        raise ValueError("This experiment requires one state/action sample per packed document")
    if action_indexes is not None:
        action_indexes = cpu_long(action_indexes)
        if action_indexes.ndim != 1 or action_indexes.numel() != state_docs.numel() * horizon:
            raise ValueError("Each observed state needs one full action chunk")
        if bool(((action_indexes < 0) | (action_indexes >= total)).any()):
            raise ValueError("Action token outside packed sequence")
        action_docs = torch.bucketize(action_indexes, ends, right=True).reshape(-1, horizon)
        if not torch.equal(action_docs, state_docs[:, None].expand_as(action_docs)):
            raise ValueError("State row and action chunk document order differ")
    rows = torch.arange(visual_indexes.numel(), dtype=torch.long)
    selected = [rows[visual_docs == doc] for doc in state_docs.unbind()]
    if any(value.numel() == 0 for value in selected):
        raise ValueError("Every action sample needs its own visual observation")
    gather_rows = pad_sequence(selected, batch_first=True, padding_value=0)
    counts = torch.tensor([value.numel() for value in selected], dtype=torch.long)
    padding = torch.arange(gather_rows.shape[1])[None] >= counts[:, None]
    return {"gather_rows": gather_rows, "padding": padding,
            "visual_count": visual_indexes.numel(), "horizon": horizon}


def pack_visual_context(vit_embeds, visual_indexes, state_indexes, sample_lens,
                        action_indexes=None, horizon=16, *, precomputed_plan=None):
    """Pack projected vision tokens per action sample, never across documents.

    The input order is native modality order. State rows and action chunks must
    identify the same document. Text-only documents and padding have no state
    and are consequently excluded. Returned padding mask follows PyTorch's
    convention: True positions are not visible to attention. The optional plan
    must be produced by build_visual_context_plan for these exact CPU metadata
    and transferred with its batch. This trusted loader path only checks shapes
    and dtypes here; all value validation already ran before the device copy.
    """
    if vit_embeds.ndim != 2 or visual_indexes is None or state_indexes is None:
        raise ValueError("Expected projected vision [N,D] and packed token indexes")
    if precomputed_plan is not None:
        rows, padding = precomputed_plan["gather_rows"], precomputed_plan["padding"]
        if (not torch.is_tensor(rows) or not torch.is_tensor(padding)
                or rows.ndim != 2 or rows.dtype != torch.long or padding.dtype != torch.bool
                or rows.shape != padding.shape or rows.shape[0] != len(state_indexes)
                or rows.shape[1] == 0 or rows.device != vit_embeds.device or padding.device != vit_embeds.device
                or precomputed_plan["visual_count"] != vit_embeds.shape[0]
                or precomputed_plan["visual_count"] != len(visual_indexes)
                or precomputed_plan["horizon"] != horizon
                or (action_indexes is not None and len(action_indexes) != rows.shape[0] * horizon)):
            raise ValueError("Precomputed visual plan does not match this packed batch")
        selected = vit_embeds.index_select(0, rows.reshape(-1)).reshape(*rows.shape, vit_embeds.shape[1])
        # Match pad_sequence's zero padding exactly and block gradients from the
        # dummy row used to make the gather shape static.
        return selected.masked_fill(padding.unsqueeze(-1), 0), padding
    device = vit_embeds.device
    visual_indexes = torch.as_tensor(visual_indexes, device=device, dtype=torch.long)
    state_indexes = torch.as_tensor(state_indexes, device=device, dtype=torch.long)
    lengths = torch.as_tensor(sample_lens, device=device, dtype=torch.long)
    if lengths.ndim != 1 or lengths.numel() == 0 or bool((lengths < 0).any()) or int(lengths.sum()) <= 0:
        raise ValueError("sample_lens must describe nonnegative packed document lengths")
    total = lengths.sum()
    if visual_indexes.ndim != 1 or visual_indexes.numel() != vit_embeds.shape[0]:
        raise ValueError("Projected visual tokens and packed indexes are not aligned")
    if state_indexes.ndim != 1 or state_indexes.numel() == 0:
        raise ValueError("Each action sample must have one observed-state token")
    for indexes in (visual_indexes, state_indexes):
        if bool(((indexes < 0) | (indexes >= total)).any()) or indexes.unique().numel() != indexes.numel():
            raise ValueError("Packed token indexes must be unique and inside document bounds")
    ends = lengths.cumsum(0)
    visual_docs = torch.bucketize(visual_indexes, ends, right=True)
    state_docs = torch.bucketize(state_indexes, ends, right=True)
    if state_docs.unique().numel() != state_docs.numel():
        raise ValueError("This experiment requires one state/action sample per packed document")
    if action_indexes is not None:
        action_indexes = torch.as_tensor(action_indexes, device=device, dtype=torch.long)
        if action_indexes.ndim != 1 or action_indexes.numel() != state_docs.numel() * horizon:
            raise ValueError("Each observed state needs one full action chunk")
        if bool(((action_indexes < 0) | (action_indexes >= total)).any()):
            raise ValueError("Action token outside packed sequence")
        action_docs = torch.bucketize(action_indexes, ends, right=True).reshape(-1, horizon)
        if not torch.equal(action_docs, state_docs[:, None].expand_as(action_docs)):
            raise ValueError("State row and action chunk document order differ")
    selected = [vit_embeds[visual_docs == doc] for doc in state_docs.unbind()]
    if any(tokens.shape[0] == 0 for tokens in selected):
        raise ValueError("Every action sample needs its own visual observation")
    padded = pad_sequence(selected, batch_first=True)
    counts = torch.tensor([tokens.shape[0] for tokens in selected], device=device)
    padding = torch.arange(padded.shape[1], device=device)[None] >= counts[:, None]
    return padded, padding


def joint_velocity(model, hidden, noisy_full, flow_time, state_full,
                   visual_tokens, visual_padding_mask):
    """One arm decoder evaluation and one hand expert evaluation per flow step."""
    decoder = model.action_decoder
    if not hasattr(decoder, "adapter") or not hasattr(decoder, "base_decoder"):
        raise ValueError("Hand experiment requires the retained multiscale predecoder")
    arm_hidden = decoder.adapter(hidden)
    arm_velocity = decoder.base_decoder(arm_hidden)
    # Native get_action already casts observed state for proprio_encoder_robot.
    # Match its inference dtype here without modifying the caller's state or
    # the separately supplied FP32 geometry normalization statistics.
    return model.hand_branch(arm_hidden, arm_velocity, noisy_full, flow_time,
                             state_full.to(dtype=noisy_full.dtype), visual_tokens, visual_padding_mask)
