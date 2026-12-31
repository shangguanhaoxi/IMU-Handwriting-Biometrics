"""Verified joint-LoRA restore and reverse-Flow sampling; no target signal input."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def metadata(directory):
    directory = Path(directory)
    manifest = read_json(directory / "dataset_manifest.json")
    split = read_json(directory / "generation_split.json")
    norm = read_json(directory / "normalization.json")
    length = read_json(directory / "length_model_train.json")
    with (directory / "sequence_lengths.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assignments = split["assignments"]
    expected = {r["subject_id"] + "::" + r["character_id"]: r["split"] for r in rows}
    if (not rows or expected != assignments
            or any(assignments.get(r["subject_id"] + "::" + r["character_id"]) != r["split"] for r in rows)
            or set(assignments.values()) != {"train", "dev", "test"}
            or len(rows) != manifest["dataset"]["record_count"]
            or any(sum(r["split"] == group for r in rows)
                   != manifest["dataset"]["split_sample_counts"][group]
                   for group in ("train", "dev", "test"))):
        raise ValueError("Inconsistent generator split metadata")
    ds = manifest["dataset"]
    if (set(ds["subject_ids"]) != {r["subject_id"] for r in rows}
            or set(ds["character_ids"]) != {r["character_id"] for r in rows}
            or len(set(ds["subject_ids"])) != len(ds["subject_ids"])
            or len(set(ds["character_ids"])) != len(ds["character_ids"])):
        raise ValueError("Generator manifest inventories inconsistent with sequence CSV")
    if (norm["fit_split"] != "train" or length["fit_split"] != "train"
            or any(norm[k] != manifest["normalization"][k] for k in ("mean", "std"))
            or set(length["subject_ids"]) != {r["subject_id"] for r in rows if r["split"] == "train"}
            or set(length["character_ids"]) != {r["character_id"] for r in rows if r["split"] == "train"}):
        raise ValueError("Generator normalizer or length model lacks consistent train-only metadata")
    return manifest, rows, norm, length


def scope(protocol, train_chars, manifest, rows, allow_exploratory=False):
    """Fail closed for an upstream subject or character overlap (Train or model-selection Dev)."""
    train = set(protocol["train_subjects"])
    chars = set(train_chars)
    used = [r for r in rows if r["split"] in {"train", "dev"}]
    # Current prepare_data computes maximum input geometry across all splits.
    # Require a training-writer/character-only manifest for strict mode too.
    exposed_writers = sorted(set(manifest["dataset"]["subject_ids"]) - train)
    exposed_chars = sorted({r["character_id"] for r in used} - chars)
    geometry_chars = sorted(set(manifest["dataset"]["character_ids"]) - chars)
    exploratory = bool(exposed_writers or exposed_chars or geometry_chars)
    if exploratory and not allow_exploratory:
        raise ValueError(
            "Generator source/adaptation metadata includes verification-held-out "
            f"writers={exposed_writers}, train/dev characters={exposed_chars}, "
            f"geometry characters={geometry_chars}. This is exploratory only; "
            "pass --allow-exploratory or use an independently fitted generator."
        )
    return {
        "exploratory": exploratory,
        "generator_manifest_extra_writers": exposed_writers,
        "generator_train_dev_extra_characters": exposed_chars,
        "generator_manifest_extra_characters": geometry_chars,
        "generator_train_writers": sorted({r["subject_id"] for r in rows if r["split"] == "train"}),
        "generator_dev_writers": sorted({r["subject_id"] for r in rows if r["split"] == "dev"}),
        "allowed_output_writers": sorted(train),
        "allowed_output_characters": sorted(chars),
        "limitation": ("A restricted output cohort cannot undo upstream generator exposure; "
                       "a strict comparison needs generator fitting, model selection and "
                       "preprocessing restricted to verification training writers/characters."),
    }


def candidates(writers, characters, rows, all_pairs=False, limit=None):
    train = {(r["subject_id"], r["character_id"]) for r in rows if r["split"] == "train"}
    seen_s = {s for s, _ in train}
    seen_c = {c for _, c in train}
    writers = sorted(set(writers))
    if not set(writers) <= seen_s:
        raise ValueError("Some requested writers have no generator training records")
    allowed_chars = sorted(set(characters) & seen_c)
    pairs = {s: [(s, c) for c in allowed_chars if all_pairs or (s, c) not in train]
             for s in writers}
    # Round robin lets a small smoke cover multiple writers, not only the first.
    ordered = [values[i] for i in range(max(map(len, pairs.values()), default=0))
               for values in pairs.values() if i < len(values)]
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit-pairs must be positive")
        ordered = ordered[:limit]
    if not ordered:
        raise ValueError("No eligible trained-writer × trained-character pairs")
    return ordered


def sample_seed(seed, subject, char, replicate):
    packed = json.dumps([seed, subject, char, replicate], ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(packed).digest()[:8], "big") % (2**63)


def load_adapter(adapter_path):
    import torch

    state = torch.load(adapter_path, map_location="cpu", weights_only=True)
    if (state.get("checkpoint_type") != "joint_vae_flow_lora"
            or state.get("schema_version") != 1 or state.get("base_weights_included") is not False):
        raise ValueError("Expected a version 1 adapter-only joint VAE/Flow checkpoint")
    return state


def restore(adapter, metadata_dir, checkpoint_dir, device, state=None):
    import torch
    from lrf_imu.checkpoints import load_flow_checkpoint, load_vae_checkpoint

    from .joint_model import JointLoRAModel
    from .lora import inject_lora, load_trainable_state_dict
    from .train_joint import _verify_checkpoints

    state = load_adapter(adapter) if state is None else state
    manifest_path = Path(metadata_dir) / "dataset_manifest.json"
    manifest = read_json(manifest_path)
    if sha(manifest_path) != state["data_manifest_sha256"]:
        raise ValueError("Metadata manifest SHA-256 differs from training checkpoint")
    subjects, chars = state["subject_ids"], state["character_ids"]
    if (subjects != manifest["dataset"]["subject_ids"]
            or chars != manifest["dataset"]["character_ids"]
            or state["config"]["input_length"] != manifest["sequence"]["model_input_length"]
            or state["config"]["latent_channels"] != 48):
        raise ValueError("Checkpoint embedding order or geometry differs from manifest")
    root = Path(checkpoint_dir)
    vae, flow = root / "vae.pt", root / "flow.pt"
    identity = _verify_checkpoints(root / "manifest.json", vae, flow)
    for key in ("manifest_sha256", "vae_sha256", "flow_sha256", "fold"):
        if identity[key] != state["base_checkpoint_identity"][key]:
            raise ValueError(f"Wrong backbone checkpoint: {key} differs from training")
    device = torch.device(device)
    v, _ = load_vae_checkpoint(vae, channels=6, latent_channels=48, down_levels=2, device=device)
    f, f_info = load_flow_checkpoint(flow, channels=6, latent_channels=48,
                                     num_classes=4, device=device)
    if int(f_info.model_width) != int(state["config"]["flow_width"]):
        raise ValueError("Flow model width differs from training")
    lora = {k: state["config"]["lora"][k] for k in ("rank", "alpha", "dropout")}
    inject_lora(v, **lora, freeze_base=True)
    inject_lora(f, **lora, freeze_base=True)
    model = JointLoRAModel(v, f, num_subjects=len(subjects), num_characters=len(chars)).to(device)
    load_trainable_state_dict(model.vae, state["vae_lora"])
    load_trainable_state_dict(model.flow, state["flow_lora_and_conditions"])
    return model.eval(), identity


def reverse_batch(model, subjects, characters, lengths, seeds, steps, norm, device,
                  latent_channels=48, *, method="euler", return_latent=False):
    """Reverse time integration; optionally return masked final latent before decoding."""
    import torch

    n = len(lengths)
    if method not in {"euler", "heun"}:
        raise ValueError("Unknown integration method")
    if not n or not n == len(subjects) == len(characters) == len(seeds) or steps < 1:
        raise ValueError("Expected aligned batch metadata and positive steps")
    shapes = {(int(length) + 15) // 16 * 16 for length in lengths}
    if len(shapes) != 1 or min(lengths) < 4:
        raise ValueError("Batch requires one compatible padded length and >=4 valid points")
    time = shapes.pop()
    mu, sd = [np.asarray(norm[k], dtype=np.float32) for k in ("mean", "std")]
    if any(x.shape != (6,) or not np.isfinite(x).all() for x in (mu, sd)) or (sd <= 0).any():
        raise ValueError("Invalid normalization")
    subject = torch.tensor(subjects, dtype=torch.long, device=device)
    char = torch.tensor(characters, dtype=torch.long, device=device)
    # Generate each noise draw independently so changing batch boundaries does not
    # change nominal noise/seeds (minor device/kernel FP differences can remain).
    with torch.inference_mode():
        z = torch.stack([
            torch.randn((latent_channels, time // 4),
                        generator=torch.Generator(device="cpu").manual_seed(seed))
            for seed in seeds
        ]).to(device)
        mask = (torch.arange(time // 4, device=device)[None, :] * 4
                < torch.tensor(lengths, device=device)[:, None])[:, None, :]
        z = z * mask
        for step in range(steps):
            t = torch.full((n,), 1.0 - step / steps, device=device)
            velocity = model.forward_flow(z, t, subject, char)
            if velocity.shape != z.shape:
                raise RuntimeError("Flow velocity shape mismatch")
            predicted = (z - velocity / steps).masked_fill(~mask, 0)
            if method == "heun":
                next_t = torch.full((n,), max(0., 1.0 - (step + 1) / steps), device=device)
                next_velocity = model.forward_flow(predicted, next_t, subject, char)
                if next_velocity.shape != z.shape:
                    raise RuntimeError("Flow velocity shape mismatch")
                z = (z - (velocity + next_velocity) / (2 * steps)).masked_fill(~mask, 0)
            else:
                z = predicted
        if not torch.isfinite(z).all():
            raise FloatingPointError("Generated latent contains NaN or infinity")
        decoded = model.vae.decode(z)
        if decoded.shape != (n, 6, time):
            raise RuntimeError(f"Unexpected VAE decode geometry {tuple(decoded.shape)}")
    values = decoded.float().cpu().numpy().transpose(0, 2, 1) * sd + mu
    if not np.isfinite(values).all():
        raise FloatingPointError("Generated samples contain NaN or infinity")
    for x, length in zip(values, lengths):
        x[length:] = 0
    return (values, z.float().cpu().numpy()) if return_latent else values
