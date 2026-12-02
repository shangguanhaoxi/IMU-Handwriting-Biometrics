from __future__ import annotations

import unittest

import numpy as np
import torch

from generation.batching import LengthBucketBatchSampler, collate_variable_length


class _FakeDataset:
    def __init__(self, lengths: list[int], padded_length: int = 64) -> None:
        self.rows = [{"valid_length": str(length)} for length in lengths]
        self.padded_length = padded_length

    def __len__(self) -> int:
        return len(self.rows)


class LengthBucketTests(unittest.TestCase):
    def test_collate_crops_to_batch_max_rounded_to_16(self) -> None:
        samples = []
        for index, valid_length in enumerate((17, 29, 25)):
            point_mask = np.zeros(64, dtype=bool)
            point_mask[:valid_length] = True
            latent_mask = np.any(point_mask.reshape(16, 4), axis=1)
            samples.append(
                {
                    "signal": np.zeros((6, 64), dtype=np.float32),
                    "mask": point_mask,
                    "latent_mask": latent_mask,
                    "valid_length": np.int64(valid_length),
                    "subject_index": np.int64(index % 2),
                    "character_index": np.int64(index),
                    "subject_id": "S{}".format(index % 2),
                    "character_id": "C{}".format(index),
                    "sample_id": "sample-{}".format(index),
                    "file_path": "S/C.xlsx",
                    "split": "train",
                }
            )

        batch = collate_variable_length(samples)
        self.assertEqual(tuple(batch["signal"].shape), (3, 6, 32))
        self.assertEqual(tuple(batch["mask"].shape), (3, 32))
        self.assertEqual(tuple(batch["latent_mask"].shape), (3, 8))
        torch.testing.assert_close(
            batch["mask"].sum(dim=1),
            torch.tensor([17, 29, 25]),
        )

    def test_collate_rejects_batch_length_beyond_prepared_maximum(self) -> None:
        sample = {
            "signal": np.zeros((6, 16), dtype=np.float32),
            "mask": np.ones(16, dtype=bool),
            "latent_mask": np.ones(4, dtype=bool),
            "valid_length": np.int64(17),
        }
        with self.assertRaises(ValueError):
            collate_variable_length([sample])

    def test_bucket_sampler_is_deterministic_and_keeps_all_indices(self) -> None:
        dataset = _FakeDataset([8, 10, 12, 30, 31, 32, 48, 50, 52, 60])
        first = list(
            LengthBucketBatchSampler(
                dataset, batch_size=2, shuffle=True, seed=17, bucket_multiplier=2
            )
        )
        second = list(
            LengthBucketBatchSampler(
                dataset, batch_size=2, shuffle=True, seed=17, bucket_multiplier=2
            )
        )
        self.assertEqual(first, second)
        flattened = [index for batch in first for index in batch]
        self.assertEqual(sorted(flattened), list(range(len(dataset))))


if __name__ == "__main__":
    unittest.main()
