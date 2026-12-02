"""Validate the downloaded LRF-IMU VAE on real handwriting sequences.

This is a reconstruction-only diagnostic. It does not fine-tune the checkpoint,
write signal arrays, or evaluate the Flow model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import SequenceDataset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable")
    return torch.device(requested)


def _load_vae_checkpoint(
    checkpoint_path: Path,
    checkpoint_manifest_path: Path | None,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    try:
        from lrf_imu.models.vae import LatentVAE1D
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import the upstream LRF-IMU package. Initialize the submodule "
            "and install it with: python -m pip install -e 'generation/lrf_imu[training]'"
        ) from exc

    if not checkpoint_path.is_file():
        raise FileNotFoundError("VAE checkpoint not found: {}".format(checkpoint_path))

    checkpoint_hash = _sha256(checkpoint_path)
    upstream_metadata: dict[str, Any] = {}
    if checkpoint_manifest_path is not None:
        if not checkpoint_manifest_path.is_file():
            raise FileNotFoundError(
                "Checkpoint manifest not found: {}".format(checkpoint_manifest_path)
            )
        upstream_metadata = json.loads(
            checkpoint_manifest_path.read_text(encoding="utf-8")
        )
        expected_hash = upstream_metadata.get("files", {}).get("vae", {}).get("sha256")
        if expected_hash and checkpoint_hash != expected_hash:
            raise RuntimeError(
                "VAE checkpoint SHA-256 does not match the supplied manifest: "
                "expected {}, got {}".format(expected_hash, checkpoint_hash)
            )
        geometry = upstream_metadata.get("geometry", {})
        if geometry.get("signal_channels") != 6:
            raise RuntimeError("Checkpoint manifest does not describe a six-channel VAE")
        if geometry.get("latent_channels") != 48 or geometry.get("latent_stride") != 4:
            raise RuntimeError(
                "Checkpoint manifest geometry is incompatible with the expected 48-channel, stride-4 VAE"
            )

    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "This script requires a PyTorch version supporting torch.load(weights_only=True)"
        ) from exc

    if not isinstance(payload, dict) or set(payload) != {"vae"}:
        raise RuntimeError(
            "Unexpected VAE checkpoint schema. Expected the single root key 'vae'."
        )

    model = LatentVAE1D(in_ch=6, z_ch=48, hidden=160, down_levels=2)
    model.load_state_dict(payload["vae"], strict=True)
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    metadata = {
        "checkpoint_file": checkpoint_path.name,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_root_keys": ["vae"],
        "upstream_model_id": upstream_metadata.get("model_id"),
        "upstream_fold": upstream_metadata.get("fold"),
        "input_channels": 6,
        "latent_channels": 48,
        "latent_stride": 4,
    }
    return model, metadata


def evaluate_split(
    model: torch.nn.Module,
    *,
    data_root: Path,
    metadata_dir: Path,
    split: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    channel_std: np.ndarray,
) -> dict[str, Any]:
    dataset = SequenceDataset(
        data_root=data_root,
        metadata_dir=metadata_dir,
        split=split,
        cache_in_memory=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    absolute_error_sum = np.zeros(6, dtype=np.float64)
    squared_error_sum = np.zeros(6, dtype=np.float64)
    valid_point_count = 0
    record_count = 0

    with torch.inference_mode():
        for batch in loader:
            signal = batch["signal"].to(device=device, dtype=torch.float32)
            mask = batch["mask"].to(device=device, dtype=torch.bool)
            reconstruction, _, _ = model(signal, deterministic=True)
            if reconstruction.shape != signal.shape:
                raise RuntimeError(
                    "VAE reconstruction shape mismatch: input {}, output {}".format(
                        tuple(signal.shape), tuple(reconstruction.shape)
                    )
                )

            error = reconstruction - signal
            valid = mask.unsqueeze(1).to(dtype=error.dtype)
            absolute_error_sum += (
                torch.sum(torch.abs(error) * valid, dim=(0, 2)).cpu().numpy()
            )
            squared_error_sum += (
                torch.sum(torch.square(error) * valid, dim=(0, 2)).cpu().numpy()
            )
            valid_point_count += int(mask.sum().item())
            record_count += int(signal.shape[0])

    if valid_point_count <= 0:
        raise RuntimeError("No valid points were evaluated in split {}".format(split))

    channel_mae = absolute_error_sum / valid_point_count
    channel_rmse = np.sqrt(squared_error_sum / valid_point_count)
    raw_channel_mae = channel_mae * channel_std
    raw_channel_rmse = channel_rmse * channel_std

    return {
        "split": split,
        "record_count": record_count,
        "valid_point_count": valid_point_count,
        "normalized": {
            "mae": float(absolute_error_sum.sum() / (valid_point_count * 6)),
            "rmse": float(
                np.sqrt(squared_error_sum.sum() / (valid_point_count * 6))
            ),
            "per_channel_mae": channel_mae.astype(float).tolist(),
            "per_channel_rmse": channel_rmse.astype(float).tolist(),
        },
        "raw_units": {
            "per_channel_mae": raw_channel_mae.astype(float).tolist(),
            "per_channel_rmse": raw_channel_rmse.astype(float).tolist(),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a masked reconstruction check for the original six-channel "
            "LRF-IMU VAE on the prepared handwriting dataset."
        )
    )
    parser.add_argument("--data-path", default="../excel")
    parser.add_argument("--metadata-dir", default="generation/data")
    parser.add_argument(
        "--vae-checkpoint",
        default="generation/checkpoint-lrf/fold_01/vae.pt",
    )
    parser.add_argument(
        "--checkpoint-manifest",
        default="generation/checkpoint-lrf/fold_01/manifest.json",
    )
    parser.add_argument("--splits", nargs="+", choices=("train", "dev"), default=("train", "dev"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        default="generation/outputs/vae_pretrained_validation.json",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        data_root = Path(args.data_path).expanduser().resolve()
        metadata_dir = Path(args.metadata_dir).expanduser().resolve()
        checkpoint_path = Path(args.vae_checkpoint).expanduser().resolve()
        manifest_path = (
            Path(args.checkpoint_manifest).expanduser().resolve()
            if args.checkpoint_manifest
            else None
        )
        if args.batch_size <= 0 or args.num_workers < 0:
            raise ValueError("batch-size must be positive and num-workers non-negative")

        dataset_manifest = json.loads(
            (metadata_dir / "dataset_manifest.json").read_text(encoding="utf-8")
        )
        normalizer = json.loads(
            (metadata_dir / "normalization.json").read_text(encoding="utf-8")
        )
        if normalizer.get("fit_split") != "train":
            raise RuntimeError("Normalization must be fitted on Train only")
        channel_std = np.asarray(normalizer["std"], dtype=np.float64)
        if channel_std.shape != (6,) or not np.isfinite(channel_std).all():
            raise RuntimeError("Invalid six-channel normalization statistics")

        input_length = int(dataset_manifest["sequence"]["model_input_length"])
        if input_length % 16 != 0:
            raise RuntimeError("Prepared input length must be divisible by 16")

        device = _resolve_device(args.device)
        model, checkpoint_metadata = _load_vae_checkpoint(
            checkpoint_path, manifest_path, device
        )

        results = []
        for split in args.splits:
            results.append(
                evaluate_split(
                    model,
                    data_root=data_root,
                    metadata_dir=metadata_dir,
                    split=split,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    device=device,
                    channel_std=channel_std,
                )
            )

        output = {
            "schema_version": 1,
            "status": "completed",
            "device": str(device),
            "model_geometry": {
                "input_channels": 6,
                "input_length": input_length,
                "latent_channels": 48,
                "latent_length": input_length // 4,
            },
            "normalization": {
                "fit_split": "train",
                "channel_names": ["ax", "ay", "az", "gx", "gy", "gz"],
                "std": channel_std.astype(float).tolist(),
            },
            "checkpoint": checkpoint_metadata,
            "splits": results,
            "limitations": [
                "This is a reconstruction diagnostic, not a generation-quality result.",
                "No gravity correction is applied by this stage; resolve the project's provisional subject-specific acceleration conventions before interpreting cross-subject results.",
                "The test split is intentionally not evaluated during this initial checkpoint diagnostic.",
            ],
        }

        output_path = Path(args.output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(output, ensure_ascii=False, indent=2))
        print("Saved metadata-only report to {}".format(output_path))
        return 0

    except Exception as exc:
        print("ERROR: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
