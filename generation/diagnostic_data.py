"""Read-only paired inputs for diagnostic commands, shared with the current manifest validator."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .data import read_six_axis_record
from .evaluate import load_samples
from .sampling import metadata, sha


def add_inputs(parser):
    parser.add_argument("--samples-dir", default="generation/outputs/all9_full/samples", type=Path)
    parser.add_argument("--metadata-dir", default="generation/data", type=Path)
    parser.add_argument("--data-path", default="../excel", type=Path)
    parser.add_argument("--protocol", default="verification/multitemplate_protocol.json", type=Path)
    parser.add_argument("--split-config", default="imu_split_config.json", type=Path)
    parser.add_argument("--include-test", action="store_true",
                        help="Explicit final reporting only; default never opens Test signal files")
    parser.add_argument("--output-dir", required=True, type=Path)


def paired_inputs(a):
    if a.output_dir.exists():
        raise ValueError("Use a new output directory")
    manifest, source, normalizer, _ = metadata(a.metadata_dir)
    splits = ("train", "dev", "test") if a.include_test else ("train", "dev")
    wanted = {(r["subject_id"], r["character_id"]) for r in source if r["split"] in splits}
    generated, run, _, _, _, selection = load_samples(
        a.samples_dir, a.protocol, a.split_config, a.metadata_dir, allowed_pairs=wanted)
    by_key = defaultdict(list)
    for r in generated:
        by_key[r["subject"], r["character"]].append(r)
    for variants in by_key.values():
        variants.sort(key=lambda r: r["replicate"])
    real = {split: [] for split in splits}
    root = a.data_path.resolve()
    for r in sorted(source, key=lambda r: r["file_path"]):
        split = r["split"]
        if split not in real:
            continue
        file = (root / r["file_path"]).resolve()
        if not file.is_relative_to(root) or sha(file) != r["sha256"]:
            raise ValueError("Real source substituted, changed or outside data root")
        x = read_six_axis_record(file)
        if len(x) != int(r["valid_length"]) or len(x) < 4:
            raise ValueError("Source length changed or is too short")
        real[split].append({**r, "key": (r["subject_id"], r["character_id"]), "signal": x})
    if not real["train"] or not real["dev"]:
        raise ValueError("Train and Dev real signals are required")
    return manifest, normalizer, real, by_key, run, selection


def canonical(rows):
    """One deterministic real record per pair; no selection by distance to generated data."""
    chosen = {}
    for r in rows:  # source rows are sorted by path
        chosen.setdefault(r["key"], r)
    return chosen
