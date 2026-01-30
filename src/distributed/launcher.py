"""Distributed training launcher utilities."""

import os
import subprocess
import sys
from pathlib import Path


def launch_distributed(
    script: str | Path,
    num_gpus: int | None = None,
    num_nodes: int = 1,
    node_rank: int = 0,
    master_addr: str = "localhost",
    master_port: int = 29500,
    args: list[str] | None = None,
) -> int:
    """
    Launch distributed training using torchrun.

    Args:
        script: Path to training script
        num_gpus: Number of GPUs per node (default: all available)
        num_nodes: Number of nodes
        node_rank: Rank of this node
        master_addr: Master node address
        master_port: Master node port
        args: Additional arguments to pass to script

    Returns:
        Exit code from torchrun
    """
    import torch

    if num_gpus is None:
        num_gpus = torch.cuda.device_count()

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={num_gpus}",
        f"--nnodes={num_nodes}",
        f"--node_rank={node_rank}",
        f"--master_addr={master_addr}",
        f"--master_port={master_port}",
        str(script),
    ]

    if args:
        cmd.extend(args)

    result = subprocess.run(cmd)
    return result.returncode


def get_distributed_env() -> dict[str, str]:
    """
    Get environment variables for distributed training.

    Returns dict of relevant env vars for debugging.
    """
    keys = [
        "LOCAL_RANK",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "SLURM_PROCID",
        "SLURM_NTASKS",
        "SLURM_LOCALID",
        "SLURM_JOB_ID",
        "CUDA_VISIBLE_DEVICES",
    ]
    return {k: os.environ.get(k, "") for k in keys if k in os.environ}
