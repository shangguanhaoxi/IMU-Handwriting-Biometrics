"""Prepare the generation metadata once from the extracted Excel dataset.

Run from the repository root:
    python -m generation.prepare_data --data-path ../excel

The command writes metadata only. Raw IMU arrays and Excel files are never copied
into this repository or serialized into the output directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from .data import (
    CHANNEL_NAMES,
    DEFAULT_INPUT_MULTIPLE,
    DataPreparationError,
    discover_record_files,
    fit_additive_length_model,
    load_character_config,
    padded_length,
    read_six_axis_record,
    split_pairs,
    summarize_lengths,
)
from .dataset import fit_channel_normalizer


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row))


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def prepare(
    *,
    data_path: str | Path,
    character_config_path: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    train_fraction: float = 0.70,
    dev_fraction: float = 0.10,
    test_fraction: float = 0.20,
    min_train_pairs_per_subject: int = 20,
    min_train_subjects_per_character: int = 3,
    max_attempts: int = 20_000,
    allow_skipped: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Scan Excel files, split complete pairs, and persist length-only metadata."""
    out = Path(output_dir)
    output_names = (
        "sequence_lengths.csv",
        "sequence_length_summary.csv",
        "generation_split.json",
        "length_model_train.json",
        "normalization.json",
        "dataset_manifest.json",
        "ignored_files.csv",
        "skipped_records.csv",
        "prepare_report.json",
    )
    existing = [name for name in output_names if (out / name).exists()]
    if existing and not overwrite:
        raise DataPreparationError(
            "Output files already exist in {}: {}. Use --overwrite only after "
            "deciding to regenerate the split and metadata.".format(out, existing)
        )

    config = load_character_config(character_config_path)
    discovered, ignored, subjects = discover_record_files(data_path, config)

    valid_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    data_root = Path(data_path).expanduser().resolve()

    for item in discovered:
        relative_path = item["relative_path"]
        path = data_root / relative_path
        try:
            raw = path.read_bytes()
            signal = read_six_axis_record(path)
            digest = hashlib.sha256(raw).hexdigest()
            sample_id = hashlib.sha256(
                (relative_path + "\0" + digest).encode("utf-8")
            ).hexdigest()[:20]
            valid_rows.append(
                {
                    "sample_id": sample_id,
                    "subject_id": item["subject_id"],
                    "character_id": item["character_id"],
                    "file_path": relative_path,
                    "suffix": item["suffix"],
                    "file_size_bytes": len(raw),
                    "sha256": digest,
                    "valid_length": int(signal.shape[0]),
                }
            )
        except Exception as exc:
            skipped.append(
                {
                    "file_path": relative_path,
                    "subject_id": item["subject_id"],
                    "character_id": item["character_id"],
                    "reason": "{}: {}".format(type(exc).__name__, str(exc)),
                }
            )

    out.mkdir(parents=True, exist_ok=True)
    _write_csv(
        out / "ignored_files.csv",
        ignored,
        ("path", "reason"),
    )
    _write_csv(
        out / "skipped_records.csv",
        skipped,
        ("file_path", "subject_id", "character_id", "reason"),
    )

    if skipped and not allow_skipped:
        report = {
            "status": "failed_due_to_skipped_records",
            "discovered_records": len(discovered),
            "valid_records": len(valid_rows),
            "skipped_records": len(skipped),
            "ignored_files": len(ignored),
            "message": "Inspect skipped_records.csv. Re-run with --allow-skipped only "
            "after confirming that skipped files should be excluded.",
        }
        _write_json(out / "prepare_report.json", report)
        raise DataPreparationError(
            "{} of {} discovered records could not be parsed. See {}/skipped_records.csv. "
            "No split was generated.".format(len(skipped), len(discovered), out)
        )

    if not valid_rows:
        raise DataPreparationError("No valid Excel records remain after parsing")

    valid_subjects = {row["subject_id"] for row in valid_rows}
    expected_subjects = set(config.get("active_subjects", subjects))
    if valid_subjects != expected_subjects:
        raise DataPreparationError(
            "Valid records no longer cover the configured subject set. "
            "Missing={}, extra={}. Do not continue with a silently reduced cohort.".format(
                sorted(expected_subjects - valid_subjects),
                sorted(valid_subjects - expected_subjects),
            )
        )

    valid_characters = {row["character_id"] for row in valid_rows}
    expected_characters = set(config["_all_characters"])
    if valid_characters != expected_characters:
        raise DataPreparationError(
            "Valid records do not cover the configured character inventory. "
            "Missing={}, extra={}. Check skipped_records.csv and the source files.".format(
                sorted(expected_characters - valid_characters),
                sorted(valid_characters - expected_characters),
            )
        )

    pairs = sorted(
        {(row["subject_id"], row["character_id"]) for row in valid_rows}
    )
    assignments, split_metadata = split_pairs(
        pairs,
        seed=seed,
        train_fraction=train_fraction,
        dev_fraction=dev_fraction,
        test_fraction=test_fraction,
        min_train_pairs_per_subject=min_train_pairs_per_subject,
        min_train_subjects_per_character=min_train_subjects_per_character,
        max_attempts=max_attempts,
    )

    for row in valid_rows:
        pair_key = "{}::{}".format(row["subject_id"], row["character_id"])
        row["split"] = assignments[pair_key]

    # The input geometry uses the longest valid sequence in the dataset, rounded
    # up to 16: VAE stride 4 followed by two Flow U-Net downsampling stages.
    max_valid_all = max(int(row["valid_length"]) for row in valid_rows)
    max_valid_train = max(
        int(row["valid_length"]) for row in valid_rows if row["split"] == "train"
    )
    model_input_length = padded_length(max_valid_all, multiple=DEFAULT_INPUT_MULTIPLE)

    length_model = fit_additive_length_model(
        valid_rows,
        max_length=model_input_length,
    )
    normalizer = fit_channel_normalizer(valid_rows, data_root)
    summaries = summarize_lengths(valid_rows)

    _write_csv(
        out / "sequence_lengths.csv",
        valid_rows,
        (
            "sample_id",
            "subject_id",
            "character_id",
            "file_path",
            "suffix",
            "file_size_bytes",
            "sha256",
            "valid_length",
            "split",
        ),
    )
    _write_csv(
        out / "sequence_length_summary.csv",
        summaries,
        (
            "scope",
            "group_type",
            "group_id",
            "count",
            "mean",
            "std",
            "min",
            "p25",
            "median",
            "p75",
            "max",
        ),
    )

    split_payload = {
        "schema_version": 1,
        "task": "subject_character_missing_pair_generation",
        "split_unit": "subject_character_pair",
        "split_metadata": split_metadata,
        "assignments": assignments,
        "sample_counts": {
            split: sum(row["split"] == split for row in valid_rows)
            for split in ("train", "dev", "test")
        },
        "pair_counts": {
            split: split_metadata["pair_counts"][split]
            for split in ("train", "dev", "test")
        },
        "subjects": subjects,
        "characters": sorted({row["character_id"] for row in valid_rows}),
    }
    _write_json(out / "generation_split.json", split_payload)
    _write_json(out / "length_model_train.json", length_model)
    _write_json(out / "normalization.json", normalizer)

    manifest = {
        "schema_version": 1,
        "task": "subject_character_missing_pair_generation",
        "signal": {
            "shape": "[channels, time]",
            "channels": list(CHANNEL_NAMES),
            "channel_count": len(CHANNEL_NAMES),
            "source": "first six numeric columns of XLSX; timestamp-aligned sheets for legacy XLS",
            "gravity_correction": "not applied by this preparation step",
            "temporal_processing": (
                "XLSX row order and numeric row count are preserved; legacy XLS gyro "
                "is interpolated onto accelerometer timestamps only for channel alignment"
            ),
            "sampling_rate_condition": False,
        },
        "sequence": {
            "valid_length_unit": "time_points",
            "short_sequence_policy": "right_zero_padding",
            "padding_mask": "1 for valid points, 0 for padded points",
            "max_valid_length_all_splits": max_valid_all,
            "max_valid_length_train": max_valid_train,
            "model_input_length": model_input_length,
            "input_length_multiple": DEFAULT_INPUT_MULTIPLE,
            "vae_latent_stride": 4,
            "flow_unet_downsampling_levels": 2,
            "minimum_readable_record_length": 2,
            "zero_rows_in_excel_are_valid_observations": True,
        },
        "dataset": {
            "record_count": len(valid_rows),
            "pair_count": len(pairs),
            "subject_ids": subjects,
            "character_ids": sorted({row["character_id"] for row in valid_rows}),
            "split_sample_counts": split_payload["sample_counts"],
            "split_pair_counts": split_payload["pair_counts"],
            "skipped_record_count": len(skipped),
            "ignored_file_count": len(ignored),
        },
        "normalization": {
            "method": normalizer["method"],
            "fit_split": normalizer["fit_split"],
            "mean": normalizer["mean"],
            "std": normalizer["std"],
            "valid_point_count": normalizer["valid_point_count"],
            "train_record_count": normalizer["train_record_count"],
            "padding_value_in_normalized_space": normalizer["padding_normalized_value"],
        },
        "leakage_controls": {
            "pair_split_disjoint": True,
            "all_subjects_and_characters_present_in_train": True,
            "length_model_fit_split": "train",
            "normalization_statistics_fit_split": "train",
        },
        "provenance": {
            "character_inventory_source": Path(character_config_path).name,
            "raw_data_root": data_root.name,
            "random_seed": int(seed),
        },
    }
    _write_json(out / "dataset_manifest.json", manifest)

    report = {
        "status": "success_with_skips" if skipped else "success",
        "discovered_records": len(discovered),
        "valid_records": len(valid_rows),
        "unique_pairs": len(pairs),
        "subjects": subjects,
        "characters": len(manifest["dataset"]["character_ids"]),
        "sample_counts": split_payload["sample_counts"],
        "pair_counts": split_payload["pair_counts"],
        "skipped_records": len(skipped),
        "ignored_files": len(ignored),
        "max_valid_length": max_valid_all,
        "model_input_length": model_input_length,
        "output_dir": str(out),
    }
    _write_json(out / "prepare_report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract six-axis sequence lengths once and create a deterministic "
            "subject-character pair split. No raw signal arrays are saved."
        )
    )
    parser.add_argument("--data-path", default="../excel")
    parser.add_argument("--character-config", default="imu_split_config.json")
    parser.add_argument("--output-dir", default="generation/data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--dev-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--min-train-pairs-per-subject", type=int, default=20)
    parser.add_argument("--min-train-subjects-per-character", type=int, default=3)
    parser.add_argument("--max-attempts", type=int, default=20_000)
    parser.add_argument(
        "--allow-skipped",
        action="store_true",
        help="continue with valid records after explicitly recording parse failures",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing metadata and split files in output-dir",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = prepare(
            data_path=args.data_path,
            character_config_path=args.character_config,
            output_dir=args.output_dir,
            seed=args.seed,
            train_fraction=args.train_fraction,
            dev_fraction=args.dev_fraction,
            test_fraction=args.test_fraction,
            min_train_pairs_per_subject=args.min_train_pairs_per_subject,
            min_train_subjects_per_character=args.min_train_subjects_per_character,
            max_attempts=args.max_attempts,
            allow_skipped=args.allow_skipped,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        print("ERROR: {}: {}".format(type(exc).__name__, exc), file=sys.stderr)
        return 2

    print("========== Generation data preparation ==========")
    for key in (
        "status",
        "discovered_records",
        "valid_records",
        "unique_pairs",
        "subjects",
        "characters",
        "sample_counts",
        "pair_counts",
        "skipped_records",
        "ignored_files",
        "max_valid_length",
        "model_input_length",
        "output_dir",
    ):
        print("{}: {}".format(key, report[key]))
    print("Metadata only; raw signal arrays were not written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
