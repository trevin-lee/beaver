"""Data transformations for preprocessing."""

from typing import Any

import numpy as np

try:
    import awkward as ak
except ImportError:
    ak = None

from beaver.config.data_config import InputGroup


class Transform:
    """Apply preprocessing transforms to input data."""

    @staticmethod
    def normalize(
        array: Any,
        center: float | None,
        scale: float,
        clip_min: float,
        clip_max: float,
    ) -> np.ndarray:
        """
        Normalize and clip values.

        Args:
            array: Input array (numpy or awkward)
            center: Value to subtract (None to skip normalization)
            scale: Value to multiply after centering
            clip_min: Minimum value after normalization
            clip_max: Maximum value after normalization

        Returns:
            Normalized numpy array
        """
        # Convert to numpy if awkward
        if ak is not None and isinstance(array, ak.Array):
            array = ak.to_numpy(array)

        array = np.asarray(array, dtype=np.float32)

        if center is not None:
            array = (array - center) * scale
            array = np.clip(array, clip_min, clip_max)

        return array

    @staticmethod
    def pad(
        array: Any,
        length: int,
        pad_value: float = 0.0,
        pad_mode: str = "constant",
    ) -> np.ndarray:
        """
        Pad or truncate array to fixed length.

        Args:
            array: Input array (numpy or awkward)
            length: Target length
            pad_value: Value to use for padding
            pad_mode: "constant" or "wrap"

        Returns:
            Padded numpy array of shape (length,)
        """
        # Handle awkward arrays
        if ak is not None and isinstance(array, ak.Array):
            # Pad with None, then fill
            padded = ak.pad_none(array, length, clip=True)
            padded = ak.fill_none(padded, pad_value)
            array = ak.to_numpy(padded)

        array = np.asarray(array, dtype=np.float32)
        current_len = len(array)

        if current_len >= length:
            return array[:length]

        if pad_mode == "constant":
            result = np.full(length, pad_value, dtype=np.float32)
            result[:current_len] = array
            return result
        elif pad_mode == "wrap":
            result = np.empty(length, dtype=np.float32)
            result[:current_len] = array
            # Wrap remaining values
            for i in range(current_len, length):
                result[i] = array[i % current_len]
            return result
        else:
            raise ValueError(f"Unknown pad_mode: {pad_mode}")

    @staticmethod
    def apply_input_group(
        data: dict[str, Any],
        group: InputGroup,
    ) -> np.ndarray:
        """
        Process an input group: normalize, pad, and stack variables.

        Args:
            data: Dictionary mapping variable names to arrays (single event)
            group: Input group configuration

        Returns:
            Array of shape (num_vars, length)
        """
        processed = []

        for var in group.variables:
            arr = data[var.name]

            # Normalize
            arr = Transform.normalize(
                arr,
                center=var.center,
                scale=var.scale,
                clip_min=var.min,
                clip_max=var.max,
            )

            # Pad to fixed length
            arr = Transform.pad(
                arr,
                length=group.length,
                pad_value=var.pad_value,
                pad_mode=group.pad_mode,
            )

            processed.append(arr)

        # Stack: (num_vars, length)
        return np.stack(processed, axis=0).astype(np.float32)

    @staticmethod
    def build_mask(
        data: dict[str, Any],
        group: InputGroup,
    ) -> np.ndarray:
        """
        Build padding mask for input group.

        Args:
            data: Dictionary mapping variable names to arrays (single event)
            group: Input group configuration

        Returns:
            Boolean mask of shape (length,) - True for real values, False for padding
        """
        # Use first variable to determine actual length
        first_var = group.variables[0].name
        arr = data[first_var]

        if ak is not None and isinstance(arr, ak.Array):
            actual_len = len(arr)
        else:
            actual_len = len(np.asarray(arr))

        mask = np.zeros(group.length, dtype=bool)
        mask[: min(actual_len, group.length)] = True
        return mask
