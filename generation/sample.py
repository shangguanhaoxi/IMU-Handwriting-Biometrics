"""Generate raw six-axis IMU for all learned writers by default."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .data import predict_length
from .sampling import (candidates, load_adapter, metadata, restore, reverse_batch,
                       sample_seed, scope, sha, write_json)


def main(argv=None):
    from omc.data import load_split_config
    from omc.engine import get_device
    from verification.protocol import load_protocol

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", default="verification/multitemplate_protocol.json", type=Path)
    p.add_argument("--split-config", default="imu_split_config.json", type=Path)
    p.add_argument("--metadata-dir", default="generation/data", type=Path)
    p.add_argument("--checkpoint-dir", default="generation/checkpoint-lrf/fold_01", type=Path)
    p.add_argument("--adapter", default="generation/outputs/joint_lora_r4_full/best_joint_lora.pt", type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--samples-per-pair", default=5, type=int)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--steps", default=10, type=int)
    p.add_argument("--batch-size", default=4, type=int)
    p.add_argument("--limit-pairs", type=int)
    p.add_argument("--all-pairs", action="store_true", help="also generate pairs seen during generator training")
    p.add_argument("--device", default="auto")
    p.add_argument("--writers", choices=("all", "verification-train"), default="all",
                   help="all learned writers/characters (default), or verification train subset")
    p.add_argument("--allow-exploratory", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if min(a.steps, a.samples_per_pair, a.batch_size) < 1 or a.seed < 0:
        p.error("steps, samples-per-pair, batch-size must be positive; seed must be nonnegative")
    if a.output_dir.exists():
        p.error("Use a new output directory (never overwrite an earlier run)")
    cfg = load_split_config(a.split_config)
    protocol = load_protocol(a.protocol, cfg["active_subjects"], cfg)
    manifest, rows, norm, length_model = metadata(a.metadata_dir)
    # Sampling/standalone quality are independent of the verification experiment.
    # The downstream CLI reapplies the fail-closed provenance check independently.
    provenance = scope(protocol, cfg["train_characters"], manifest, rows, True)
    known_s = {r["subject_id"] for r in rows if r["split"] == "train"}
    known_c = {r["character_id"] for r in rows if r["split"] == "train"}
    writers = sorted(known_s if a.writers == "all" else set(protocol["train_subjects"]))
    characters = sorted(known_c if a.writers == "all" else set(cfg["train_characters"]) & known_c)
    pairs = candidates(writers, characters, rows, a.all_pairs, a.limit_pairs)
    if len({s for s, _ in pairs}) != len(writers) and a.limit_pairs is None:
        raise ValueError("No eligible pairs for some writers; inspect metadata or use --all-pairs")
    if provenance["exploratory"]:
        print("Standalone generation; downstream comparison with this generator is exploratory.",
              flush=True)
    device = get_device(a.device)
    adapter = load_adapter(a.adapter)
    model, base = restore(a.adapter, a.metadata_dir, a.checkpoint_dir, device, adapter)
    subjects = {v: k for k, v in enumerate(adapter["subject_ids"])}
    chars = {v: k for k, v in enumerate(adapter["character_ids"])}
    buckets = defaultdict(list)
    planned = []
    train_pairs = {(r["subject_id"], r["character_id"]) for r in rows if r["split"] == "train"}
    for subject, char in pairs:
        length = predict_length(length_model, subject, char)
        if not 4 <= length <= manifest["sequence"]["model_input_length"]:
            raise ValueError(f"Predicted length {length} is outside supported geometry")
        for replicate in range(a.samples_per_pair):
            padded = (length + 15) // 16 * 16
            record = {
                "sample_id": f"syn_{len(planned):06d}", "subject": subject, "character": char,
                "replicate": replicate, "seed": sample_seed(a.seed, subject, char, replicate),
                "valid_length": length, "padded_length": padded,
                "pair_seen_in_generator_train": (subject, char) in train_pairs,
            }
            planned.append(record)
            buckets[padded].append(record)
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out / "signals").mkdir()
    hashes = {name: sha(a.metadata_dir / name) for name in (
        "dataset_manifest.json", "generation_split.json", "normalization.json",
        "length_model_train.json", "sequence_lengths.csv")}
    run = {
        "schema_version": 2, "status": "in_progress", "downstream_scope": provenance,
        "writer_scope": a.writers, "allowed_writers": writers, "allowed_characters": characters,
        "adapter_sha256": sha(a.adapter), "adapter_epoch": adapter["epoch"],
        "base_checkpoint": {k: v for k, v in base.items() if not k.endswith("_path")},
        "generator_metadata_sha256": hashes, "protocol_sha256": sha(a.protocol),
        "split_config_sha256": sha(a.split_config),
        "signal_axes": ["ax", "ay", "az", "gx", "gy", "gz"],
        "layout": "time,channel", "units": "original recording units", "padding_raw_value": 0,
        "timestamp_policy": "no timestamps generated, regular verification sample-rate assumption",
        "noise": "per-record seed on CPU", "master_seed": a.seed, "steps": a.steps,
        "samples_per_pair": a.samples_per_pair, "pair_policy": "all" if a.all_pairs else "missing_generator_train",
        "record_count": len(planned), "pair_count": len(pairs),
        "counts_by_writer": dict(Counter(r["subject"] for r in planned)),
    }
    write_json(out / "run.json", run)
    finished = 0
    for padded in sorted(buckets):
        records = buckets[padded]
        for start in range(0, len(records), a.batch_size):
            batch = records[start:start + a.batch_size]
            values = reverse_batch(model, [subjects[r["subject"]] for r in batch],
                                   [chars[r["character"]] for r in batch],
                                   [r["valid_length"] for r in batch], [r["seed"] for r in batch],
                                   a.steps, norm, device)
            for record, value in zip(batch, values, strict=True):
                name = "signals/" + record["sample_id"] + ".npy"
                np.save(out / name, value, allow_pickle=False)
                record.update(path=name, sha256=sha(out / name))
            finished += len(batch)
            print(f"generated={finished}/{len(planned)} padded_points={padded}", flush=True)
    write_json(out / "samples.json", planned)
    run.update(status="completed", samples_sha256=sha(out / "samples.json"))
    write_json(out / "run.json", run)
    print(f"Saved {finished} exploratory={provenance['exploratory']} records to {out}", flush=True)


if __name__ == "__main__":
    main()
