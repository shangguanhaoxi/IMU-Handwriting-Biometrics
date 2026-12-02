"""Joint LoRA fine-tuning of the pretrained LRF-IMU VAE and Flow U-Net.

Run from the repository root after preparing generation/data and downloading a
matched six-channel VAE/Flow checkpoint pair:

    python -m pip install -e "generation/lrf_imu[training]"
    python -m generation.train_joint --device cuda

The optimizer updates VAE LoRA, Flow LoRA, and new Subject/Character embeddings
in the same backward pass. The pretrained base weights remain frozen.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .batching import LengthBucketBatchSampler, collate_variable_length
from .dataset import SequenceDataset
from .joint_model import JointLoRAModel
from .lora import (
    inject_lora,
    trainable_parameters,
    trainable_state_dict,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_file_hash(manifest: Mapping[str, Any], kind: str) -> str:
    files = manifest.get("files", {})
    if not isinstance(files, Mapping):
        raise ValueError("checkpoint manifest must contain a 'files' mapping")
    candidates = (kind, kind + ".pt", kind + "_checkpoint")
    for candidate in candidates:
        entry = files.get(candidate)
        if isinstance(entry, Mapping):
            value = entry.get("sha256") or entry.get("sha_256")
            if value:
                return str(value).lower()
        elif isinstance(entry, str) and len(entry) == 64:
            return entry.lower()
    raise ValueError(
        "checkpoint manifest has no SHA-256 entry for {!r}; expected "
        "manifest['files'][{!r}]['sha256']".format(kind, kind)
    )


def _verify_checkpoints(
    manifest_path: Path, vae_path: Path, flow_path: Path
) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError("Checkpoint manifest not found: {}".format(manifest_path))
    if not vae_path.is_file():
        raise FileNotFoundError("VAE checkpoint not found: {}".format(vae_path))
    if not flow_path.is_file():
        raise FileNotFoundError("Flow checkpoint not found: {}".format(flow_path))

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    geometry = manifest.get("geometry", {})
    if geometry:
        if geometry.get("signal_channels") != 6:
            raise ValueError("The selected checkpoint pair is not six-channel")
        if geometry.get("latent_channels") != 48 or geometry.get("latent_stride") != 4:
            raise ValueError("The selected checkpoint pair has incompatible VAE latent geometry")

    expected_vae = _manifest_file_hash(manifest, "vae")
    expected_flow = _manifest_file_hash(manifest, "flow")
    actual_vae = _sha256(vae_path)
    actual_flow = _sha256(flow_path)
    if actual_vae != expected_vae:
        raise ValueError(
            "VAE checkpoint SHA-256 mismatch: manifest={}, actual={}".format(
                expected_vae, actual_vae
            )
        )
    if actual_flow != expected_flow:
        raise ValueError(
            "Flow checkpoint SHA-256 mismatch: manifest={}, actual={}".format(
                expected_flow, actual_flow
            )
        )

    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "vae_path": str(vae_path),
        "vae_sha256": actual_vae,
        "flow_path": str(flow_path),
        "flow_sha256": actual_flow,
        "fold": manifest.get("fold"),
        "sensor_configuration": manifest.get("sensor_configuration"),
        "geometry": dict(geometry),
    }


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable")
    return torch.device(requested)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _masked_sample_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over valid time points/channels, then equal-weight samples."""
    if values.ndim != 3 or mask.ndim != 2:
        raise ValueError("values must be [B,C,T] and mask must be [B,T]")
    if values.shape[0] != mask.shape[0] or values.shape[-1] != mask.shape[-1]:
        raise ValueError("values and mask have incompatible batch/time dimensions")
    valid = mask.to(device=values.device, dtype=values.dtype).unsqueeze(1)
    numerator = (values * valid).sum(dim=(1, 2))
    denominator = (
        mask.to(device=values.device, dtype=values.dtype).sum(dim=1)
        * values.shape[1]
    ).clamp_min(1.0)
    return (numerator / denominator).mean()


def compute_joint_losses(
    model: JointLoRAModel,
    batch: Mapping[str, Any],
    *,
    beta: float,
    l1_weight: float,
    l2_weight: float,
    vae_loss_weight: float,
    flow_loss_weight: float,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Compute masked VAE + latent Flow Matching losses without detaching z0."""
    device = next(model.parameters()).device
    # A DataLoader collates arrays into Tensors, but direct calls (including
    # gradient tests) may supply NumPy arrays. Accept both without detaching
    # an existing Tensor or changing the VAE/Flow gradient path.
    x = torch.as_tensor(batch["signal"], device=device, dtype=torch.float32)
    point_mask = torch.as_tensor(batch["mask"], device=device, dtype=torch.bool)
    latent_mask = torch.as_tensor(
        batch["latent_mask"], device=device, dtype=torch.bool
    )
    subject_ids = torch.as_tensor(
        batch["subject_index"], device=device, dtype=torch.long
    )
    character_ids = torch.as_tensor(
        batch["character_index"], device=device, dtype=torch.long
    )

    if x.shape[-1] % 16 != 0:
        raise ValueError("each batch time length must be divisible by 16")
    if point_mask.shape != (x.shape[0], x.shape[-1]):
        raise ValueError("point mask does not match the input signal")
    if latent_mask.shape != (x.shape[0], x.shape[-1] // 4):
        raise ValueError("latent mask does not match the VAE stride-4 geometry")
    if torch.any(point_mask.sum(dim=1) <= 0):
        raise ValueError("every sequence must contain at least one valid point")

    reconstruction, mu, logvar = model.forward_vae(x)
    if reconstruction.shape != x.shape:
        raise RuntimeError(
            "VAE reconstruction shape {} does not match input {}".format(
                tuple(reconstruction.shape), tuple(x.shape)
            )
        )
    if (
        mu.shape != logvar.shape
        or mu.shape[1] != 48
        or mu.shape[-1] != latent_mask.shape[-1]
    ):
        raise RuntimeError(
            "VAE latent geometry {} does not match latent mask {}".format(
                tuple(mu.shape), tuple(latent_mask.shape)
            )
        )

    squared_error = torch.square(reconstruction - x)
    absolute_error = torch.abs(reconstruction - x)
    recon_l2 = _masked_sample_mean(squared_error, point_mask)
    recon_l1 = _masked_sample_mean(absolute_error, point_mask)
    kl_per_position = 0.5 * (
        torch.exp(logvar) + torch.square(mu) - 1.0 - logvar
    )
    kl = _masked_sample_mean(kl_per_position, latent_mask)
    vae_loss = l2_weight * recon_l2 + l1_weight * recon_l1 + beta * kl

    latent_valid = latent_mask.unsqueeze(1).to(dtype=mu.dtype)
    # The posterior mean remains attached to the VAE encoder graph. Flow loss
    # therefore updates both Flow LoRA and VAE encoder LoRA.
    z0 = mu * latent_valid
    noise = torch.randn(
        z0.shape,
        device=z0.device,
        dtype=z0.dtype,
        generator=generator,
    ) * latent_valid
    times = torch.rand(
        z0.shape[0],
        device=z0.device,
        dtype=torch.float32,
        generator=generator,
    )
    t_view = times.to(dtype=z0.dtype)[:, None, None]
    z_t = ((1.0 - t_view) * z0 + t_view * noise) * latent_valid
    target_velocity = (noise - z0) * latent_valid

    predicted_velocity = model.forward_flow(
        z_t, times, subject_ids, character_ids
    )
    if predicted_velocity.shape != target_velocity.shape:
        raise RuntimeError(
            "Flow velocity shape {} does not match target {}".format(
                tuple(predicted_velocity.shape), tuple(target_velocity.shape)
            )
        )
    flow_loss = _masked_sample_mean(
        torch.square(predicted_velocity - target_velocity), latent_mask
    )
    total = vae_loss_weight * vae_loss + flow_loss_weight * flow_loss

    return {
        "total": total,
        "vae": vae_loss,
        "reconstruction": l2_weight * recon_l2 + l1_weight * recon_l1,
        "recon_l1": recon_l1,
        "recon_l2": recon_l2,
        "kl": kl,
        "flow": flow_loss,
    }


def _mean_metrics(
    values: list[tuple[int, dict[str, float]]]
) -> dict[str, float]:
    if not values:
        raise RuntimeError("a data loader produced no batches")
    total_samples = sum(count for count, _ in values)
    if total_samples <= 0:
        raise RuntimeError("a data loader produced no samples")
    keys = values[0][1].keys()
    return {
        key: float(sum(count * item[key] for count, item in values) / total_samples)
        for key in keys
    }


def _run_epoch(
    model: JointLoRAModel,
    loader: DataLoader,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    beta: float,
    l1_weight: float,
    l2_weight: float,
    vae_loss_weight: float,
    flow_loss_weight: float,
    grad_clip: float,
    validation_seed: int | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    generator = None
    if validation_seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(validation_seed))

    metrics: list[tuple[int, dict[str, float]]] = []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            losses = compute_joint_losses(
                model,
                batch,
                beta=beta,
                l1_weight=l1_weight,
                l2_weight=l2_weight,
                vae_loss_weight=vae_loss_weight,
                flow_loss_weight=flow_loss_weight,
                generator=generator,
            )
            if training:
                losses["total"].backward()
                parameters = [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ]
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
                optimizer.step()

            metrics.append(
                (
                    int(batch["signal"].shape[0]),
                    {
                        key: float(value.detach().cpu())
                        for key, value in losses.items()
                    },
                )
            )
    return _mean_metrics(metrics)


def _save_adapter_checkpoint(
    path: Path,
    *,
    model: JointLoRAModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_validation_loss: float,
    config: Mapping[str, Any],
    checkpoint_identity: Mapping[str, Any],
    data_manifest_sha256: str,
    subject_ids: Sequence[str],
    character_ids: Sequence[str],
    vae_lora_report: Mapping[str, Any],
    flow_lora_report: Mapping[str, Any],
    history: Sequence[Mapping[str, Any]],
) -> None:
    """Save adapter tensors only; pretrained base model weights are not duplicated."""
    payload = {
        "schema_version": 1,
        "checkpoint_type": "joint_vae_flow_lora",
        "epoch": int(epoch),
        "best_validation_loss": float(best_validation_loss),
        "config": dict(config),
        "base_checkpoint_identity": dict(checkpoint_identity),
        "data_manifest_sha256": str(data_manifest_sha256),
        "subject_ids": list(subject_ids),
        "character_ids": list(character_ids),
        "vae_lora": trainable_state_dict(model.vae),
        "flow_lora_and_conditions": trainable_state_dict(model.flow),
        "lora_reports": {
            "vae": dict(vae_lora_report),
            "flow": dict(flow_lora_report),
        },
        "history": [dict(item) for item in history],
        "optimizer": optimizer.state_dict(),
        "base_weights_included": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Jointly fine-tune pretrained six-channel LRF-IMU VAE and Flow "
            "using LoRA on Train pairs, with Dev-only model selection."
        )
    )
    parser.add_argument("--data-path", default="../excel")
    parser.add_argument("--metadata-dir", default="generation/data")
    parser.add_argument(
        "--checkpoint-dir", default="generation/checkpoint-lrf/fold_01"
    )
    parser.add_argument(
        "--vae-checkpoint", default=None,
        help="default: <checkpoint-dir>/vae.pt",
    )
    parser.add_argument(
        "--flow-checkpoint", default=None,
        help="default: <checkpoint-dir>/flow.pt",
    )
    parser.add_argument(
        "--checkpoint-manifest", default=None,
        help="default: <checkpoint-dir>/manifest.json",
    )
    parser.add_argument("--output-dir", default="generation/outputs/joint_lora")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--vae-lr", type=float, default=5e-5)
    parser.add_argument("--flow-lr", type=float, default=1e-4)
    parser.add_argument("--embedding-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--l1-weight", type=float, default=0.1)
    parser.add_argument("--l2-weight", type=float, default=0.5)
    parser.add_argument("--vae-loss-weight", type=float, default=1.0)
    parser.add_argument("--flow-loss-weight", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing existing joint-LoRA outputs in output-dir",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
            raise ValueError("epochs, patience, and batch-size must be positive")
        if args.num_workers < 0:
            raise ValueError("num-workers must be non-negative")
        for name in ("vae_lr", "flow_lr", "embedding_lr", "lora_alpha"):
            if float(getattr(args, name)) <= 0:
                raise ValueError("{} must be positive".format(name))
        for name in (
            "beta",
            "l1_weight",
            "l2_weight",
            "vae_loss_weight",
            "flow_loss_weight",
        ):
            if float(getattr(args, name)) < 0:
                raise ValueError("{} must be non-negative".format(name))
        if args.vae_loss_weight <= 0 or args.flow_loss_weight <= 0:
            raise ValueError("both VAE and Flow loss weights must be positive")
        if args.l1_weight + args.l2_weight <= 0:
            raise ValueError("at least one reconstruction weight must be positive")
        if args.lora_rank <= 0 or args.grad_clip < 0 or args.weight_decay < 0:
            raise ValueError("invalid LoRA rank, gradient clip, or weight decay")
        if not 0.0 <= args.lora_dropout < 1.0:
            raise ValueError("lora-dropout must lie in [0, 1)")

        try:
            from lrf_imu.checkpoints import load_flow_checkpoint, load_vae_checkpoint
        except ImportError as exc:
            raise RuntimeError(
                "Install the pinned upstream package first: "
                "python -m pip install -e 'generation/lrf_imu[training]'"
            ) from exc

        device = _resolve_device(args.device)
        _set_seed(args.seed)

        data_root = Path(args.data_path).expanduser().resolve()
        metadata_dir = Path(args.metadata_dir).expanduser().resolve()
        checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
        vae_path = (
            Path(args.vae_checkpoint).expanduser().resolve()
            if args.vae_checkpoint
            else checkpoint_dir / "vae.pt"
        )
        flow_path = (
            Path(args.flow_checkpoint).expanduser().resolve()
            if args.flow_checkpoint
            else checkpoint_dir / "flow.pt"
        )
        checkpoint_manifest_path = (
            Path(args.checkpoint_manifest).expanduser().resolve()
            if args.checkpoint_manifest
            else checkpoint_dir / "manifest.json"
        )

        checkpoint_identity = _verify_checkpoints(
            checkpoint_manifest_path, vae_path, flow_path
        )
        dataset_manifest_path = metadata_dir / "dataset_manifest.json"
        if not dataset_manifest_path.is_file():
            raise FileNotFoundError(
                "Prepared dataset manifest not found: {}".format(dataset_manifest_path)
            )
        data_manifest_sha256 = _sha256(dataset_manifest_path)

        train_dataset = SequenceDataset(
            data_root=data_root,
            metadata_dir=metadata_dir,
            split="train",
            cache_in_memory=not args.no_cache,
        )
        dev_dataset = SequenceDataset(
            data_root=data_root,
            metadata_dir=metadata_dir,
            split="dev",
            cache_in_memory=not args.no_cache,
        )
        input_length = int(train_dataset.target_length)
        if input_length % 16 != 0:
            raise ValueError(
                "prepared model_input_length={} is not divisible by 16".format(
                    input_length
                )
            )
        if input_length < 16:
            raise ValueError("prepared input length must be at least 16")

        pin_memory = device.type == "cuda"
        train_batch_sampler = LengthBucketBatchSampler(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            seed=args.seed,
        )
        dev_batch_sampler = LengthBucketBatchSampler(
            dev_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_variable_length,
        )
        dev_loader = DataLoader(
            dev_dataset,
            batch_sampler=dev_batch_sampler,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_variable_length,
        )
        if len(train_loader) == 0 or len(dev_loader) == 0:
            raise RuntimeError("Train and Dev loaders must both contain batches")

        vae, vae_inspection = load_vae_checkpoint(
            vae_path,
            channels=6,
            latent_channels=48,
            down_levels=2,
            device=device,
        )
        flow_unet, flow_inspection = load_flow_checkpoint(
            flow_path,
            channels=6,
            latent_channels=48,
            num_classes=4,
            device=device,
        )
        if int(flow_inspection.model_width) != int(flow_unet.model_ch):
            raise RuntimeError("Flow checkpoint inspection and loaded model width disagree")

        vae_report = inject_lora(
            vae,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            freeze_base=True,
        )
        flow_report = inject_lora(
            flow_unet,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            freeze_base=True,
        )

        subject_ids = list(train_dataset.subject_ids)
        character_ids = list(train_dataset.character_ids)
        model = JointLoRAModel(
            vae,
            flow_unet,
            num_subjects=len(subject_ids),
            num_characters=len(character_ids),
        ).to(device)

        vae_parameters = trainable_parameters(model.vae)
        flow_parameters = trainable_parameters(model.flow.unet)
        condition_parameters = (
            list(model.flow.subject_embedding.parameters())
            + list(model.flow.character_embedding.parameters())
        )
        if not vae_parameters or not flow_parameters or not condition_parameters:
            raise RuntimeError("VAE LoRA, Flow LoRA, and condition embeddings must all train")

        optimizer = torch.optim.AdamW(
            [
                {"params": vae_parameters, "lr": args.vae_lr, "name": "vae_lora"},
                {"params": flow_parameters, "lr": args.flow_lr, "name": "flow_lora"},
                {
                    "params": condition_parameters,
                    "lr": args.embedding_lr,
                    "name": "subject_character_embeddings",
                },
            ],
            betas=(0.9, 0.95),
            weight_decay=args.weight_decay,
        )

        config = {
            "method": "joint_lora_fine_tuning",
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "patience": int(args.patience),
            "batch_size": int(args.batch_size),
            "num_workers": int(args.num_workers),
            "batching": {
                "sampler": "length_bucketed",
                "batch_padding": "dynamic right padding to batch maximum rounded up to 16",
                "bucket_multiplier": 20,
            },
            "input_length": input_length,
            "latent_length": input_length // 4,
            "latent_channels": 48,
            "flow_width": int(flow_inspection.model_width),
            "lora": {
                "rank": int(args.lora_rank),
                "alpha": float(args.lora_alpha),
                "dropout": float(args.lora_dropout),
                "grouped_convolutions": "frozen",
            },
            "learning_rates": {
                "vae_lora": float(args.vae_lr),
                "flow_lora": float(args.flow_lr),
                "subject_character_embeddings": float(args.embedding_lr),
            },
            "objective": {
                "vae_loss_weight": float(args.vae_loss_weight),
                "flow_loss_weight": float(args.flow_loss_weight),
                "l2_weight": float(args.l2_weight),
                "l1_weight": float(args.l1_weight),
                "beta": float(args.beta),
                "flow_equations": {
                    "z0": "attached VAE posterior mean",
                    "z1": "masked Gaussian noise",
                    "zt": "(1-t)z0 + t*z1",
                    "target": "z1-z0",
                    "model_time": "1000*t",
                },
            },
            "split_protocol": "generation/data/generation_split.json",
            "train_record_count": len(train_dataset),
            "dev_record_count": len(dev_dataset),
            "subject_ids": subject_ids,
            "character_ids": character_ids,
            "vae_checkpoint": str(vae_path),
            "flow_checkpoint": str(flow_path),
            "checkpoint_manifest": str(checkpoint_manifest_path),
            "data_manifest": str(dataset_manifest_path),
            "vae_checkpoint_inspection": vae_inspection.to_mapping(),
            "flow_checkpoint_inspection": flow_inspection.to_mapping(),
            "vae_lora_injection": vae_report.to_mapping(),
            "flow_lora_injection": flow_report.to_mapping(),
            "base_weights_frozen": True,
            "joint_gradient_path": "Flow loss -> VAE encoder LoRA; VAE loss -> VAE encoder and decoder LoRA",
            "test_split_used_for_training_or_selection": False,
        }

        output_dir = Path(args.output_dir).expanduser().resolve()
        expected_outputs = (
            "train_config.json",
            "best_joint_lora.pt",
            "last_joint_lora.pt",
            "history.csv",
            "train_summary.json",
        )
        existing_outputs = [
            name for name in expected_outputs if (output_dir / name).exists()
        ]
        if existing_outputs and not args.overwrite:
            raise FileExistsError(
                "joint-LoRA output files already exist: {}. Use --overwrite only "
                "after deciding to replace this experiment.".format(existing_outputs)
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "train_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        print("========== Joint LoRA fine-tuning ==========")
        print("device:", device)
        print("records: train={}, dev={}".format(len(train_dataset), len(dev_dataset)))
        print("maximum input/latent length: {}/{}".format(input_length, input_length // 4))
        print("batching: length-bucketed with per-batch padding rounded to 16")
        print(
            "LoRA modules: VAE={}, Flow={}".format(
                vae_report.adapter_count, flow_report.adapter_count
            )
        )
        print(
            "trainable parameters: VAE={}, Flow={}, conditions={}".format(
                sum(p.numel() for p in vae_parameters),
                sum(p.numel() for p in flow_parameters),
                sum(p.numel() for p in condition_parameters),
            )
        )

        history: list[dict[str, Any]] = []
        best_validation = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0
        best_path = output_dir / "best_joint_lora.pt"
        last_path = output_dir / "last_joint_lora.pt"

        for epoch in range(1, args.epochs + 1):
            train_metrics = _run_epoch(
                model,
                train_loader,
                device=device,
                optimizer=optimizer,
                beta=args.beta,
                l1_weight=args.l1_weight,
                l2_weight=args.l2_weight,
                vae_loss_weight=args.vae_loss_weight,
                flow_loss_weight=args.flow_loss_weight,
                grad_clip=args.grad_clip,
            )
            validation_metrics = _run_epoch(
                model,
                dev_loader,
                device=device,
                optimizer=None,
                beta=args.beta,
                l1_weight=args.l1_weight,
                l2_weight=args.l2_weight,
                vae_loss_weight=args.vae_loss_weight,
                flow_loss_weight=args.flow_loss_weight,
                grad_clip=0.0,
                validation_seed=args.seed + 100_000,
            )
            if not all(np.isfinite(value) for value in train_metrics.values()):
                raise FloatingPointError(
                    "non-finite Train loss detected at epoch {}".format(epoch)
                )
            if not all(np.isfinite(value) for value in validation_metrics.values()):
                raise FloatingPointError(
                    "non-finite Dev loss detected at epoch {}".format(epoch)
                )

            record: dict[str, Any] = {"epoch": epoch}
            for key, value in train_metrics.items():
                record["train_" + key] = value
            for key, value in validation_metrics.items():
                record["dev_" + key] = value
            history.append(record)

            improved = validation_metrics["total"] < best_validation
            if improved:
                best_validation = validation_metrics["total"]
                best_epoch = epoch
                epochs_without_improvement = 0
                _save_adapter_checkpoint(
                    best_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_validation_loss=best_validation,
                    config=config,
                    checkpoint_identity=checkpoint_identity,
                    data_manifest_sha256=data_manifest_sha256,
                    subject_ids=subject_ids,
                    character_ids=character_ids,
                    vae_lora_report=vae_report.to_mapping(),
                    flow_lora_report=flow_report.to_mapping(),
                    history=history,
                )
            else:
                epochs_without_improvement += 1

            _save_adapter_checkpoint(
                last_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_validation_loss=best_validation,
                config=config,
                checkpoint_identity=checkpoint_identity,
                data_manifest_sha256=data_manifest_sha256,
                subject_ids=subject_ids,
                character_ids=character_ids,
                vae_lora_report=vae_report.to_mapping(),
                flow_lora_report=flow_report.to_mapping(),
                history=history,
            )

            print(
                "epoch {:03d}/{:03d} | train total {:.6f} (vae {:.6f}, flow {:.6f}) "
                "| dev total {:.6f} (vae {:.6f}, flow {:.6f}){}".format(
                    epoch,
                    args.epochs,
                    train_metrics["total"],
                    train_metrics["vae"],
                    train_metrics["flow"],
                    validation_metrics["total"],
                    validation_metrics["vae"],
                    validation_metrics["flow"],
                    " *" if improved else "",
                )
            )

            with (output_dir / "history.csv").open(
                "w", encoding="utf-8-sig", newline=""
            ) as handle:
                fieldnames = list(history[0].keys())
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(history)

            if epochs_without_improvement >= args.patience:
                print(
                    "Early stopping at epoch {} (best epoch {}).".format(
                        epoch, best_epoch
                    )
                )
                break

        summary = {
            "status": "completed",
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "best_dev_total_loss": best_validation,
            "best_checkpoint": str(best_path),
            "last_checkpoint": str(last_path),
            "history_csv": str(output_dir / "history.csv"),
            "trainable_parameter_counts": {
                "vae_lora": sum(p.numel() for p in vae_parameters),
                "flow_lora": sum(p.numel() for p in flow_parameters),
                "subject_character_embeddings": sum(
                    p.numel() for p in condition_parameters
                ),
            },
            "test_split_used": False,
        }
        (output_dir / "train_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    except Exception as exc:
        print("ERROR: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
