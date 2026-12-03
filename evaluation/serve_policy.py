"""Serve a baseline or separate-hand checkpoint under historical method 2."""
import argparse
import asyncio
import logging
import os
from pathlib import Path
import sys

from protocol import (EVALUATION_PROTOCOL, TASKS, read, write, sha,
                      runtime_paths, task_robot_type)


def check_wire_dependencies():
    # run_server imports these lazily; fail before allocating/loading model weights.
    from openpi_client import msgpack_numpy
    from websockets.asyncio.server import serve
    if not callable(msgpack_numpy.Packer) or not callable(serve):
        raise ImportError('OpenPI msgpack/WebSocket server dependencies are incomplete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    for name, digest in plan['evaluation_code_sha256'].items():
        if sha(Path(__file__).resolve().parent / name) != digest:
            raise ValueError('Evaluation source changed after plan creation: ' + name)
    arm = task_robot_type(args.task)
    checkpoint = Path(plan['checkpoint']).resolve()
    if (args.task not in plan['tasks'] or plan['evaluation_protocol'] != EVALUATION_PROTOCOL
            or plan['policy'] not in ('baseline', 'expert')
            or (plan['policy'] == 'expert' and arm != plan['robot_type'])):
        raise ValueError('Policy/task/protocol assignment differs from the plan')
    for name, digest in plan['checkpoint_identity'].items():
        if sha(checkpoint / name) != digest:
            raise ValueError('Checkpoint changed after plan creation: ' + name)
    config = Path(plan['task_configs'][args.task])
    if sha(config) != plan['task_config_sha256'][args.task]:
        raise ValueError('Task configuration changed after plan creation')
    if os.environ.get('BEINGH_MOT_ATTENTION') != 'flash2':
        raise ValueError('Method 2 requires the patched native FlashAttention-2 runtime')
    sys.path[:0] = [str(path) for path in runtime_paths()]
    check_wire_dependencies()

    import numpy as np
    import torch
    from dexjoco_beingh import data_config
    from dexjoco_beingh.adapter import convert_observation, convert_action
    from dexjoco_beingh.checkpoint import validate_checkpoint
    from dexjoco_beingh.contract import layout, EMBODIMENT_TAG, INSTRUCTION_TEMPLATE
    from dexjoco_beingh.serve import run_server
    from dexjoco_training.dataset import build_dexjoco_image_transform
    import beingh_hand_expert.fast_attention as attention_runtime

    data_config.register()
    spec = layout(arm)
    variant = 'rand_obj__' + args.task
    artifact = validate_checkpoint(checkpoint, arm, 'dexjoco', variant)
    training_tasks = sorted({entry['task'] for entry in artifact['training_datasets']})
    expected_tasks = sorted(sum(TASKS.values(), [])) if plan['policy'] == 'baseline' else sorted(TASKS[arm])
    if training_tasks != expected_tasks:
        raise ValueError('Checkpoint training tasks differ from this policy family')
    if plan['policy'] == 'baseline':
        from BeingH.inference.beingh_policy import BeingHPolicy
        if (checkpoint / 'hand_expert_manifest.json').exists():
            raise ValueError('Use --policy expert for checkpoints with a separate hand branch')
        policy = BeingHPolicy(
            model_path=str(checkpoint), data_config_name=spec['data_config'],
            dataset_name='dexjoco', embodiment_tag=EMBODIMENT_TAG,
            instruction_template=INSTRUCTION_TEMPLATE, device='cuda:0',
            metadata_variant=variant, stats_selection_mode='task',
            num_inference_timesteps=4, enable_rtc=False, mpg_lambda=0.0)
        if hasattr(policy.model, 'hand_branch') or getattr(policy.model.config, 'hand_expert_experiment', None):
            raise ValueError('The baseline must retain the native full-slot architecture')
        policy.image_transform = build_dexjoco_image_transform(is_train=False, image_size=224)
    else:
        if arm == 'single_arm':
            from beingh_hand_expert.openloop_policy import OpenLoopHandPolicy as HandPolicy
        else:
            from beingh_hand_expert.openloop_dual_policy import OpenLoopDualHandPolicy as HandPolicy
        descriptor = read(checkpoint / 'hand_expert_manifest.json')
        if (descriptor.get('architecture') != 'beingh05_multiscale_separate_hand_crossattention_fk_v1'
                or descriptor.get('native_hand_action_output_used') is not False
                or descriptor.get('native_hand_action_input') != 'zero_in_training_and_inference'
                or descriptor.get('observed_hand_state') != 'preserved'):
            raise ValueError('The expert checkpoint architecture or slot contract differs')
        policy = HandPolicy(checkpoint, args.task, device='cuda:0')
        if policy.model.hand_branch.config.robot_type != arm:
            raise ValueError('Wrong single/dual-arm hand branch')

    if (policy.action_chunk_length != 16 or policy.model.config.num_inference_timesteps != 4
            or policy.model.num_inference_timesteps != 4 or policy.enable_rtc
            or getattr(policy.model.config, 'mpg_lambda', 0) != 0
            or policy.stats_source != 'variant:' + variant
            or policy.model.config.force_image_size != 224
            or not policy.model.use_expert or policy.model.config.attn_mode != 'causal'):
        raise ValueError('Actual policy differs from method-2 H16/flow4/normalization settings')
    if getattr(policy.model.config, 'action_attention_backend', None) not in (None, 'auto', 'flash2'):
        raise ValueError('Checkpoint would override the required FlashAttention-2 backend')
    if ({key: tuple(value) for key, value in policy.unified_mapping.items()}
            != {key: tuple(value) for key, value in spec['unified_mapping'].items()}):
        raise ValueError('Native Allegro slot mapping changed')
    if any(parameter.dtype != torch.bfloat16 for parameter in policy.model.parameters()):
        raise ValueError('Method 2 uses BF16 model parameters')
    policy.model.requires_grad_(False)
    policy.model.eval()
    metadata = {
        'evaluation_protocol': EVALUATION_PROTOCOL, 'benchmark': 'dexjoco',
        'policy': plan['policy'], 'checkpoint': str(checkpoint),
        'checkpoint_step': plan['checkpoint_step'],
        'checkpoint_stage_step': plan['checkpoint_stage_step'], 'run_id': plan['run_id'],
        'training_tasks': training_tasks, 'inference_task': args.task,
        'inference_regime': 'rand_obj', 'robot_type': arm, 'action_horizon': 16,
        'action_dim': spec['policy_dim'], 'state_dim': spec['state_dim'],
        'metadata_variant': variant, 'normalization_stats_source': policy.stats_source,
        'weights_sha256': {'model.safetensors': plan['checkpoint_identity']['model.safetensors']},
        'arm_flow_steps': 4, 'hand_flow_steps': 4, 'joint_flow_steps': 4,
        'flow_architecture': 'shared_native_full_slot' if plan['policy'] == 'baseline' else 'native_arm_separate_hand_expert_joint_flow',
        'independent_hand_expert': plan['policy'] == 'expert',
        'native_hand_action_input': 'preserved' if plan['policy'] == 'baseline' else 'zero_in_training_and_inference',
        'native_hand_action_output_used': plan['policy'] == 'baseline',
        'observed_hand_state': 'preserved', 'seed_rule': 'seed + task-local request index',
        'seed': plan['seed'], 'rtc': False, 'attention_backend_requested': 'flash2',
        'evaluation_dtype': 'bfloat16', 'historical_comparison_is_strictly_paired': False,
        'implementation_sha256': plan['evaluation_code_sha256'],
    }

    class Adapter:
        calls = 0

        def infer(self, observation):
            converted = convert_observation(observation, arm)
            seed = (plan['seed'] + self.calls) % (2**31)
            self.calls += 1
            before = attention_runtime.backend_statistics()
            # Historical method 2: no warmup and no per-episode noise reset.
            with torch.random.fork_rng(devices=[0]), torch.no_grad():
                torch.manual_seed(seed)
                actions = convert_action(policy.get_action(converted), arm, 16)
            after = attention_runtime.backend_statistics()
            if (after['cuda_kernel_calls'] <= before['cuda_kernel_calls']
                    or after['fallback_calls'] != before['fallback_calls']):
                raise ValueError('Inference did not use the required native FlashAttention-2 path')
            if actions.shape != (16, spec['policy_dim']) or not np.isfinite(actions).all():
                raise ValueError('Invalid native action chunk')
            metadata['attention_backend_actual'] = 'flash2'
            if self.calls == 1:
                write(args.plan.parent / (args.task + '.inference_verification.json'), {
                    'run_id': plan['run_id'], 'shape': list(actions.shape), 'finite': True,
                    'seed': seed, 'attention_backend_actual': 'flash2'})
            return {'actions': actions}

    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_server(Adapter(), metadata, '127.0.0.1', args.port))


if __name__ == '__main__':
    main()
