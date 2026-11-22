"""Distributed training context."""

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistributedContext:
    """
    Context for distributed training.

    Provides a clean interface to distributed training state.
    """

    rank: int
    world_size: int
    local_rank: int
    is_main: bool
    backend: str | None = None

    @classmethod
    def from_env(cls) -> "DistributedContext":
        """
        Create context from environment variables.

        Automatically detects distributed training setup from:
        - PyTorch distributed (LOCAL_RANK, RANK, WORLD_SIZE)
        - SLURM (SLURM_PROCID, SLURM_NTASKS)
        """
        # Check for PyTorch distributed env vars
        if "LOCAL_RANK" in os.environ:
            local_rank = int(os.environ["LOCAL_RANK"])
            rank = int(os.environ.get("RANK", local_rank))
            world_size = int(os.environ.get("WORLD_SIZE", 1))

            # Initialize process group
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            if not dist.is_initialized() and world_size > 1:
                if torch.cuda.is_available():
                    torch.cuda.set_device(local_rank)
                dist.init_process_group(backend=backend)

            return cls(
                rank=rank,
                world_size=world_size,
                local_rank=local_rank,
                is_main=(rank == 0),
                backend=backend,
            )

        # Check for SLURM
        if "SLURM_PROCID" in os.environ:
            rank = int(os.environ["SLURM_PROCID"])
            world_size = int(os.environ.get("SLURM_NTASKS", 1))
            local_rank = int(os.environ.get("SLURM_LOCALID", rank))

            backend = "nccl" if torch.cuda.is_available() else "gloo"
            if not dist.is_initialized() and world_size > 1:
                if torch.cuda.is_available():
                    torch.cuda.set_device(local_rank)
                dist.init_process_group(backend=backend)

            return cls(
                rank=rank,
                world_size=world_size,
                local_rank=local_rank,
                is_main=(rank == 0),
                backend=backend,
            )

        # Single process
        return cls.single_process()

    @classmethod
    def single_process(cls) -> "DistributedContext":
        """Create context for single process (non-distributed) training."""
        return cls(
            rank=0,
            world_size=1,
            local_rank=0,
            is_main=True,
            backend=None,
        )

    @property
    def is_distributed(self) -> bool:
        """Check if running in distributed mode."""
        return self.world_size > 1

    @property
    def device(self) -> torch.device:
        """Get device for this process."""
        if torch.cuda.is_available():
            return torch.device(f"cuda:{self.local_rank}")
        return torch.device("cpu")

    def barrier(self) -> None:
        """Synchronize all processes."""
        if self.is_distributed:
            dist.barrier()

    def all_reduce(self, tensor: torch.Tensor, op: str = "sum") -> torch.Tensor:
        """
        All-reduce tensor across processes.

        Args:
            tensor: Tensor to reduce
            op: Reduction operation ("sum", "mean", "max", "min")

        Returns:
            Reduced tensor
        """
        if not self.is_distributed:
            return tensor

        ops = {
            "sum": dist.ReduceOp.SUM,
            "mean": dist.ReduceOp.SUM,
            "max": dist.ReduceOp.MAX,
            "min": dist.ReduceOp.MIN,
        }

        dist.all_reduce(tensor, op=ops[op])

        if op == "mean":
            tensor = tensor / self.world_size

        return tensor

    def cleanup(self) -> None:
        """Cleanup distributed resources."""
        if self.is_distributed and dist.is_initialized():
            dist.destroy_process_group()
