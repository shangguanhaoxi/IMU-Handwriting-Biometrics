"""Length-aware batching for variable-length IMU sequences.

The pretrained Flow U-Net uses GroupNorm over temporal positions. Grouping
similar sequence lengths and cropping each batch to its own padded maximum
reduces the influence of large right-padding regions on those statistics.
Every batch length remains divisible by 16 for the VAE + Flow geometry.
"""

from __future__ import annotations

import math
import random
from typing import Any, Iterator, Sequence

import numpy as np
from torch.utils.data import Sampler, default_collate


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Batch nearby sequence lengths together to reduce per-batch padding."""

    def __init__(
        self,
        dataset: Any,
        *,
        batch_size: int,
        shuffle: bool,
        seed: int = 42,
        bucket_multiplier: int = 20,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0 or bucket_multiplier <= 0:
            raise ValueError("batch_size and bucket_multiplier must be positive")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.bucket_multiplier = int(bucket_multiplier)
        self.drop_last = bool(drop_last)
        self.lengths = [int(row["valid_length"]) for row in dataset.rows]
        if not self.lengths:
            raise ValueError("cannot create a sampler for an empty dataset")
        self._epoch = 0

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self._epoch)
        self._epoch += 1

        ordered = sorted(range(len(self.lengths)), key=self.lengths.__getitem__)
        bucket_size = self.batch_size * self.bucket_multiplier
        buckets = [
            ordered[start : start + bucket_size]
            for start in range(0, len(ordered), bucket_size)
        ]
        if self.shuffle:
            rng.shuffle(buckets)
            for bucket in buckets:
                rng.shuffle(bucket)

        batches: list[list[int]] = []
        for bucket in buckets:
            for start in range(0, len(bucket), self.batch_size):
                batch = bucket[start : start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)
        yield from batches


def collate_variable_length(
    samples: Sequence[dict[str, Any]], *, input_multiple: int = 16
) -> dict[str, Any]:
    """Crop globally padded samples to the current batch's aligned maximum."""
    if not samples:
        raise ValueError("cannot collate an empty batch")
    if input_multiple <= 0:
        raise ValueError("input_multiple must be positive")

    max_valid = max(int(sample["valid_length"]) for sample in samples)
    batch_length = int(math.ceil(max_valid / input_multiple) * input_multiple)
    available_length = min(int(sample["signal"].shape[-1]) for sample in samples)
    if batch_length > available_length:
        raise ValueError(
            "batch-aligned length {} exceeds the prepared sequence length {}".format(
                batch_length, available_length
            )
        )
    if batch_length // 4 <= 0:
        raise ValueError("batch latent length must be positive")

    cropped: list[dict[str, Any]] = []
    for sample in samples:
        item = dict(sample)
        item["signal"] = sample["signal"][:, :batch_length]
        item["mask"] = sample["mask"][:batch_length]
        item["latent_mask"] = sample["latent_mask"][: batch_length // 4]
        cropped.append(item)

    return default_collate(cropped)


__all__ = ["LengthBucketBatchSampler", "collate_variable_length"]
