"""Train-only normalization and fixed-length sequence Dataset for generation."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .data import DataPreparationError, read_six_axis_record


def _resolve_source_path(root: Path, relative_path: str) -> Path:
    source_path = (root / relative_path).resolve()
    try:
        source_path.relative_to(root)
    except ValueError as exc:
        raise DataPreparationError(
            "Sequence metadata path escapes the configured data root: {}".format(relative_path)
        ) from exc
    return source_path


def fit_channel_normalizer(
    rows: Sequence[Mapping[str, Any]], data_root: str | Path
) -> dict[str, Any]:
    """Fit per-axis population mean/std over valid Train points only.

    The online parallel-variance update avoids concatenating all source arrays.
    The returned statistics describe raw signal values; padding is later set to
    the standardized value corresponding to raw physical zero.
    """
    root = Path(data_root).expanduser().resolve()
    train_rows = [row for row in rows if row["split"] == "train"]
    if not train_rows:
        raise DataPreparationError("Cannot fit normalization: Train split is empty")

    count = 0
    mean = np.zeros(6, dtype=np.float64)
    m2 = np.zeros(6, dtype=np.float64)
    total_records = 0

    for row in train_rows:
        source_path = _resolve_source_path(root, str(row["file_path"]))
        expected_hash = str(row.get("sha256", ""))
        if expected_hash:
            actual_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                raise DataPreparationError(
                    "Source file changed after metadata extraction: {}".format(row["file_path"])
                )
        signal = read_six_axis_record(source_path)
        expected_length = int(row["valid_length"])
        if len(signal) != expected_length:
            raise DataPreparationError(
                "Sequence length changed after metadata extraction for {}: "
                "CSV={}, current={}".format(row["file_path"], expected_length, len(signal))
            )

        batch_count = int(signal.shape[0])
        batch_mean = signal.astype(np.float64).mean(axis=0)
        centered = signal.astype(np.float64) - batch_mean
        batch_m2 = np.square(centered).sum(axis=0)

        if count == 0:
            mean = batch_mean
            m2 = batch_m2
            count = batch_count
        else:
            combined = count + batch_count
            delta = batch_mean - mean
            mean = mean + delta * (batch_count / combined)
            m2 = m2 + batch_m2 + np.square(delta) * (count * batch_count / combined)
            count = combined
        total_records += 1

    variance = np.maximum(m2 / max(count, 1), 0.0)
    raw_std = np.sqrt(variance)
    constant_channels = np.flatnonzero(raw_std < 1e-6).tolist()
    safe_std = np.where(raw_std < 1e-6, 1.0, raw_std)

    return {
        "schema_version": 1,
        "method": "train_only_per_channel_zscore_population_std",
        "fit_split": "train",
        "channel_names": ["ax", "ay", "az", "gx", "gy", "gz"],
        "mean": mean.astype(float).tolist(),
        "std": safe_std.astype(float).tolist(),
        "raw_std": raw_std.astype(float).tolist(),
        "constant_channel_indices": [int(index) for index in constant_channels],
        "valid_point_count": int(count),
        "train_record_count": int(total_records),
        "padding_raw_value": 0.0,
        "padding_normalized_value": (-mean / safe_std).astype(float).tolist(),
    }


def downsample_valid_mask(mask: np.ndarray, factor: int = 4) -> np.ndarray:
    """Map a point mask to latent time; a latent cell is valid if any input point is."""
    values = np.asarray(mask, dtype=bool)
    if values.ndim < 1:
        raise ValueError("mask must have at least one dimension")
    if factor <= 0 or values.shape[-1] % factor != 0:
        raise ValueError(
            "mask time length must be divisible by the positive downsampling factor"
        )
    reshaped = values.reshape(*values.shape[:-1], values.shape[-1] // factor, factor)
    return np.any(reshaped, axis=-1)


def normalize_and_pad(
    signal: np.ndarray,
    *,
    valid_length: int,
    target_length: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return [6,T] standardized signal and [T] mask with raw-zero padding."""
    values = np.asarray(signal, dtype=np.float32)
    mean_array = np.asarray(mean, dtype=np.float32)
    std_array = np.asarray(std, dtype=np.float32)

    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError("signal must have shape [time, 6]")
    if mean_array.shape != (6,) or std_array.shape != (6,):
        raise ValueError("mean and std must each contain six channel values")
    if np.any(std_array <= 0) or not np.isfinite(std_array).all():
        raise ValueError("normalization std must be finite and positive")
    if valid_length != len(values):
        raise ValueError("valid_length must equal the number of supplied signal rows")
    if valid_length <= 0 or target_length < valid_length:
        raise ValueError("target_length must be >= valid_length > 0")

    normalized = (values - mean_array[None, :]) / std_array[None, :]
    padding_value = -mean_array / std_array
    padded = np.empty((target_length, 6), dtype=np.float32)
    padded[:] = padding_value[None, :]
    padded[:valid_length] = normalized

    mask = np.zeros(target_length, dtype=bool)
    mask[:valid_length] = True
    return padded.T.copy(), mask


class SequenceDataset:
    """Read one prepared split and return padded six-axis sequences.

    The Dataset loads only the requested split. With cache_in_memory=True (the
    default), parsed arrays are kept in RAM after the first read so Excel files
    are not reparsed every training epoch.
    """

    def __init__(
        self,
        *,
        data_root: str | Path,
        metadata_dir: str | Path,
        split: str,
        cache_in_memory: bool = True,
    ) -> None:
        if split not in {"train", "dev", "test"}:
            raise ValueError("split must be train, dev, or test")

        self.data_root = Path(data_root).expanduser().resolve()
        self.metadata_dir = Path(metadata_dir).expanduser().resolve()
        self.split = split
        self.cache_in_memory = bool(cache_in_memory)

        manifest_path = self.metadata_dir / "dataset_manifest.json"
        normalizer_path = self.metadata_dir / "normalization.json"
        lengths_path = self.metadata_dir / "sequence_lengths.csv"
        for path in (manifest_path, normalizer_path, lengths_path):
            if not path.is_file():
                raise FileNotFoundError("Prepared metadata file is missing: {}".format(path))

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.normalizer = json.loads(normalizer_path.read_text(encoding="utf-8"))
        self.target_length = int(self.manifest["sequence"]["model_input_length"])
        if self.normalizer.get("fit_split") != "train":
            raise DataPreparationError("Normalization statistics must be fitted on Train only")
        self.mean = np.asarray(self.normalizer["mean"], dtype=np.float32)
        self.std = np.asarray(self.normalizer["std"], dtype=np.float32)
        if (
            self.mean.shape != (6,)
            or self.std.shape != (6,)
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.std).all()
            or np.any(self.std <= 0)
        ):
            raise DataPreparationError("Expected finite six-channel mean and positive std")
        if self.target_length % 16 != 0:
            raise DataPreparationError("Manifest model_input_length must be divisible by 16")
        self.subject_ids = list(self.manifest["dataset"]["subject_ids"])
        self.character_ids = list(self.manifest["dataset"]["character_ids"])
        self.subject_to_index = {
            subject: index for index, subject in enumerate(self.subject_ids)
        }
        self.character_to_index = {
            character: index for index, character in enumerate(self.character_ids)
        }

        with lengths_path.open("r", encoding="utf-8-sig", newline="") as handle:
            all_rows = list(csv.DictReader(handle))
        self.rows = [row for row in all_rows if row["split"] == split]
        if not self.rows:
            raise DataPreparationError("No rows found for split {!r}".format(split))

        for row in self.rows:
            if row["subject_id"] not in self.subject_to_index:
                raise DataPreparationError("Unknown subject ID in sequence CSV")
            if row["character_id"] not in self.character_to_index:
                raise DataPreparationError("Unknown character ID in sequence CSV")

        self._cache: dict[int, dict[str, Any]] = {}
        if self.cache_in_memory:
            for index in range(len(self.rows)):
                self._cache[index] = self._load_item(index)

    def __len__(self) -> int:
        return len(self.rows)

    def _load_item(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        source_path = _resolve_source_path(self.data_root, row["file_path"])
        expected_hash = str(row.get("sha256", ""))
        if expected_hash:
            actual_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                raise DataPreparationError(
                    "Source file changed after metadata extraction: {}".format(row["file_path"])
                )
        signal = read_six_axis_record(source_path)
        valid_length = int(row["valid_length"])
        if len(signal) != valid_length:
            raise DataPreparationError(
                "Source sequence length changed for {}: expected {}, got {}".format(
                    row["file_path"], valid_length, len(signal)
                )
            )

        padded, mask = normalize_and_pad(
            signal,
            valid_length=valid_length,
            target_length=self.target_length,
            mean=self.mean,
            std=self.std,
        )
        latent_mask = downsample_valid_mask(mask, factor=4)
        return {
            "signal": padded,
            "mask": mask,
            "latent_mask": latent_mask,
            "valid_length": np.int64(valid_length),
            "subject_index": np.int64(self.subject_to_index[row["subject_id"]]),
            "character_index": np.int64(self.character_to_index[row["character_id"]]),
            "subject_id": row["subject_id"],
            "character_id": row["character_id"],
            "sample_id": row["sample_id"],
            "file_path": row["file_path"],
            "split": self.split,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self.rows)
        if index < 0 or index >= len(self.rows):
            raise IndexError(index)
        if self.cache_in_memory:
            item = self._cache[index]
            return {
                key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in item.items()
            }
        return self._load_item(index)


__all__ = [
    "SequenceDataset",
    "downsample_valid_mask",
    "fit_channel_normalizer",
    "normalize_and_pad",
]
