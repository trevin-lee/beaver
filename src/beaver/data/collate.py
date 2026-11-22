"""Collate functions for batching."""

from typing import Any

import torch


def collate_fn(
    batch: list[tuple[dict, dict, dict]],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """
    Collate function for BeaverDataset.

    Takes list of (inputs, labels, observers) and stacks into batched tensors.

    Args:
        batch: List of (inputs, labels, observers) tuples

    Returns:
        Tuple of (batched_inputs, batched_labels, batched_observers)
    """
    inputs_list, labels_list, observers_list = zip(*batch, strict=True)

    # Stack inputs
    inputs: dict[str, torch.Tensor] = {}
    for key in inputs_list[0].keys():
        inputs[key] = torch.stack([x[key] for x in inputs_list])

    # Stack labels
    labels: dict[str, torch.Tensor] = {}
    for key in labels_list[0].keys():
        labels[key] = torch.stack([x[key] for x in labels_list])

    # Collect observers (keep as lists for variable-length data)
    observers: dict[str, Any] = {}
    if observers_list[0]:
        for key in observers_list[0].keys():
            observers[key] = [x[key] for x in observers_list]

    return inputs, labels, observers
