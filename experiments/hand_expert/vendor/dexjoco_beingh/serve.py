"""Serve a validated, fine-tuned Being-H05 policy over the OpenPI wire protocol."""

import argparse
import asyncio
import http
import json
import logging
import time
import traceback

from .checkpoint import CheckpointError, validate_checkpoint
from .contract import EMBODIMENT_TAG, INSTRUCTION_TEMPLATE, REPRESENTATION, layout


async def run_server(policy, metadata, host, port):
    from openpi_client import msgpack_numpy
    import websockets
    from websockets.asyncio.server import serve

    async def health_check(connection, request):
        if request.path == "/healthz":
            return connection.respond(http.HTTPStatus.OK, "OK\n")
        if request.path == "/metadata":
            response = connection.respond(http.HTTPStatus.OK, json.dumps(metadata) + "\n")
            response.headers["Content-Type"] = "application/json"
            return response
        return None

    async def handler(connection):
        packer = msgpack_numpy.Packer()
        await connection.send(packer.pack(metadata))
        async for message in connection:
            try:
                observation = msgpack_numpy.unpackb(message)
                started = time.monotonic()
                result = policy.infer(observation)
                result["server_timing"] = {"infer_ms": (time.monotonic() - started) * 1000}
                await connection.send(packer.pack(result))
            except websockets.ConnectionClosed:
                return
            except Exception:
                logging.exception("Policy request failed")
                await connection.send(traceback.format_exc())
                await connection.close(code=1011, reason="Policy inference failed")
                return

    async with serve(handler, host, port, compression=None, max_size=32 * 1024 * 1024,
                     process_request=health_check) as server:
        logging.info("Ready: ws://%s:%d; horizon=%d", host, port, metadata["action_horizon"])
        await server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--robot-type", required=True, choices=["single_arm", "dual_arm"])
    parser.add_argument("--dataset-name", default="dexjoco")
    parser.add_argument("--metadata-variant")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--num-inference-timesteps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    try:
        artifact = validate_checkpoint(args.checkpoint, args.robot_type, args.dataset_name, args.metadata_variant)
    except CheckpointError as exc:
        parser.exit(2, f"Checkpoint not ready: {exc}\n")
    if args.check_only:
        print(json.dumps({"status": "artifact_contract_valid", "checkpoint": artifact["checkpoint"],
                          "action_horizon": artifact["action_horizon"]}))
        return
    if args.num_inference_timesteps is not None and args.num_inference_timesteps < 1:
        parser.error("--num-inference-timesteps must be positive")

    # Heavy imports intentionally follow artifact validation.
    import random
    import numpy as np
    import torch
    from . import data_config
    from BeingH.inference.beingh_policy import BeingHPolicy
    from dexjoco_training.dataset import build_dexjoco_image_transform
    from .adapter import DexJoCoBeingHAdapter

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    data_config.register()
    spec = layout(args.robot_type)
    policy = BeingHPolicy(
        model_path=artifact["checkpoint"], data_config_name=spec["data_config"],
        dataset_name=args.dataset_name, embodiment_tag=EMBODIMENT_TAG,
        instruction_template=INSTRUCTION_TEMPLATE, device=args.device,
        metadata_variant=args.metadata_variant, stats_selection_mode="task",
        num_inference_timesteps=args.num_inference_timesteps,
        enable_rtc=False,
    )
    policy.image_transform = build_dexjoco_image_transform(
        is_train=False, image_size=policy.model.config.force_image_size)
    adapter = DexJoCoBeingHAdapter(policy, args.robot_type)
    manifest = artifact["manifest"]
    training_tasks = sorted({entry["task"] for entry in artifact["training_datasets"]})
    if not training_tasks:
        training_tasks = manifest.get("training_tasks", [manifest.get("training_task")])
    inference_task = manifest.get("training_task")
    inference_regime = manifest.get("training_regime")
    if artifact["selected_dataset"]:
        inference_task = artifact["selected_dataset"]["task"]
        inference_regime = artifact["selected_dataset"]["regime"]
    elif args.metadata_variant and "__" in args.metadata_variant:
        inference_regime, inference_task = args.metadata_variant.split("__", 1)
    metadata = {
        "benchmark": "dexjoco", "policy": "beingh05", "representation": REPRESENTATION,
        "robot_type": args.robot_type, "action_horizon": policy.action_chunk_length,
        "action_dim": spec["policy_dim"], "state_dim": spec["state_dim"],
        "camera_keys": spec["camera_keys"], "checkpoint": artifact["checkpoint"],
        "dataset_name": args.dataset_name, "metadata_variant": args.metadata_variant,
        "training_task": manifest.get("training_task"), "training_tasks": training_tasks,
        "training_regime": manifest.get("training_regime"),
        "inference_task": inference_task, "inference_regime": inference_regime,
        "rtc": False, "seed": args.seed,
    }
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_server(adapter, metadata, args.host, args.port))


if __name__ == "__main__":
    main()
