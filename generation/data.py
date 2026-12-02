"""Data discovery, six-axis Excel reading, pair splitting, and length metadata.

This module deliberately does not apply gravity correction, signal time warping,
or signal normalization. XLSX row order and row count are preserved; legacy
XLS may interpolate gyroscope values onto accelerometer timestamps only to
align the two sheets. Generation-specific splitting and metadata remain
independent of OMC training code.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


CHANNEL_NAMES = ("ax", "ay", "az", "gx", "gy", "gz")
SUPPORTED_SUFFIXES = {".xlsx", ".xls"}
SPLIT_NAMES = ("train", "dev", "test")
DEFAULT_INPUT_MULTIPLE = 16


class DataPreparationError(ValueError):
    """Raised when the generation data contract cannot be satisfied."""


def load_character_config(path: str | Path) -> dict[str, Any]:
    """Load the existing character inventory without reusing its character split."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError("Character config does not exist: {}".format(config_path))
    config = json.loads(config_path.read_text(encoding="utf-8"))

    keys = ("train_characters", "val_characters", "test_characters")
    if any(not isinstance(config.get(key), list) for key in keys):
        raise DataPreparationError(
            "Character config must contain train_characters, val_characters, "
            "and test_characters lists"
        )
    groups = [config[key] for key in keys]
    if any(not group for group in groups):
        raise DataPreparationError("All character inventory lists must be non-empty")
    if any(
        not isinstance(character, str) or not character.strip()
        for group in groups
        for character in group
    ):
        raise DataPreparationError("Character IDs must be non-empty strings")

    flattened = [character for group in groups for character in group]
    if len(flattened) != len(set(flattened)):
        raise DataPreparationError("Character inventory contains duplicates or overlaps")

    active = config.get("active_subjects")
    if active is not None:
        if (
            not isinstance(active, list)
            or not active
            or any(not isinstance(subject, str) or not subject.strip() for subject in active)
        ):
            raise DataPreparationError("active_subjects must be a non-empty string list")
        if len(active) != len(set(active)):
            raise DataPreparationError("active_subjects contains duplicates")

        retired = config.get("retired_duplicate_subjects", {})
        if not isinstance(retired, dict) or set(retired).intersection(active):
            raise DataPreparationError("retired_duplicate_subjects is invalid")
        if any(subject not in active for subject in retired.values()):
            raise DataPreparationError("Retired subjects must map to an active subject")

    config["_all_characters"] = flattened
    return config


def identify_character(stem: str, known_characters: Sequence[str]) -> str | None:
    """Match a character filename, optionally followed by a documented trial suffix."""
    for character in sorted(known_characters, key=len, reverse=True):
        if stem == character:
            return character
        if stem.startswith(character):
            suffix = stem[len(character) :]
            if re.match(r"^(?:[_\-.\s（(第]|\d)", suffix):
                return character
    return None


def discover_record_files(
    data_root: str | Path, character_config: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[str]]:
    """Discover files under <data_root>/<subject>/ and identify known characters."""
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(
            "Expected an extracted data directory containing subject folders: {}".format(root)
        )

    known_characters = list(character_config["_all_characters"])
    records: list[dict[str, Any]] = []
    ignored: list[dict[str, str]] = []

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.name.startswith("~$"):
            ignored.append(
                {"path": path.relative_to(root).as_posix(), "reason": "Excel temporary/lock file"}
            )
            continue

        relative = path.relative_to(root).as_posix()
        parts = Path(relative).parts
        if len(parts) < 2:
            ignored.append({"path": relative, "reason": "not under <data_root>/<subject>/"})
            continue

        character = identify_character(path.stem, known_characters)
        if character is None:
            ignored.append({"path": relative, "reason": "filename not in character inventory"})
            continue

        records.append(
            {
                "subject_id": parts[0],
                "character_id": character,
                "relative_path": relative,
                "suffix": path.suffix.lower(),
            }
        )

    if not records:
        raise DataPreparationError(
            "No supported Excel records found. Expected <data_root>/<subject>/<character>.xlsx"
        )

    records.sort(
        key=lambda row: (row["subject_id"], row["character_id"], row["relative_path"])
    )
    subjects = sorted({row["subject_id"] for row in records})

    expected_subjects = character_config.get("active_subjects")
    if expected_subjects is not None and set(subjects) != set(expected_subjects):
        raise DataPreparationError(
            "Detected subject folders do not match active_subjects. "
            "Extra={}, missing={}. Check retired duplicate folders and the data root.".format(
                sorted(set(subjects) - set(expected_subjects)),
                sorted(set(expected_subjects) - set(subjects)),
            )
        )

    retired = set(character_config.get("retired_duplicate_subjects", {}))
    if retired.intersection(subjects):
        raise DataPreparationError(
            "Retired duplicate subject folders are present: {}".format(
                sorted(retired.intersection(subjects))
            )
        )

    return records, ignored, subjects


def _numeric_table(frame: pd.DataFrame) -> np.ndarray:
    """Match the existing OMC numeric-row cleanup convention."""
    array = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if array.size == 0:
        raise DataPreparationError("Empty numeric spreadsheet")

    array = array[~np.isnan(array).all(axis=1)]
    if len(array) == 0:
        raise DataPreparationError("Spreadsheet contains no numeric rows")

    keep_columns = np.isfinite(array).sum(axis=0) >= max(2, int(0.8 * len(array)))
    array = array[:, keep_columns]
    array = array[np.isfinite(array).all(axis=1)]

    if array.shape[1] < 3 or len(array) < 2:
        raise DataPreparationError(
            "Insufficient numeric cells after cleanup: {}".format(array.shape)
        )
    return array


def _unit_to_seconds(timestamps: np.ndarray, fallback_sample_rate: float) -> np.ndarray:
    differences = np.diff(timestamps)
    positive = differences[np.isfinite(differences) & (differences > 0)]
    if not len(positive):
        return np.arange(len(timestamps), dtype=np.float64) / fallback_sample_rate

    median = float(np.median(positive))
    scales = (1.0, 1e-3, 1e-6, 1e-9)
    scale = min(
        scales,
        key=lambda value: abs(math.log(max(median * value * fallback_sample_rate, 1e-8))),
    )
    return (timestamps - timestamps[0]) * scale


def _extract_time_signal(
    array: np.ndarray, fallback_sample_rate: float
) -> tuple[np.ndarray, np.ndarray]:
    if array.shape[1] < 4:
        return (
            np.arange(len(array), dtype=np.float64) / fallback_sample_rate,
            array[:, :3],
        )

    timestamps = array[:, 0]
    if np.mean(np.diff(timestamps) > 0) < 0.85:
        timestamps = array[:, -1]
        if np.mean(np.diff(timestamps) > 0) < 0.85:
            raise DataPreparationError("Cannot recognize timestamp column")
        signal = array[:, :3]
    else:
        signal = array[:, 1:4]

    return _unit_to_seconds(timestamps, fallback_sample_rate), signal


def read_six_axis_record(
    file_path: str | Path, *, fallback_sample_rate: float = 100.0
) -> np.ndarray:
    """Read one record as [time, 6] float32 without gravity correction or time warping.

    XLSX: the first six numeric columns are interpreted as ax, ay, az, gx, gy, gz,
    with source row order and row count preserved after numeric-row cleanup.
    Legacy XLS: accelerometer and gyroscope sheets are timestamp-aligned; gyro
    values may be interpolated onto accelerometer timestamps for channel alignment.

    Zero-valued rows are retained. The Excel file's actual numeric row count is the
    effective sequence length; this function does not infer padding from zero values.
    """
    path = Path(file_path)
    suffix = path.suffix.lower()
    raw = path.read_bytes()

    if suffix == ".xlsx":
        frame = pd.read_excel(io.BytesIO(raw), header=None, engine="openpyxl")
        array = _numeric_table(frame)
        if array.shape[1] < 6:
            raise DataPreparationError(
                "Expected at least six numeric columns in {} but got {}".format(
                    path.name, array.shape
                )
            )
        signal = array[:, :6]

    elif suffix == ".xls":
        book = pd.ExcelFile(io.BytesIO(raw), engine="xlrd")
        names = book.sheet_names
        if len(names) < 2:
            raise DataPreparationError(
                "Legacy XLS requires separate accelerometer and gyroscope sheets"
            )

        def sheet_score(name: str, words: Sequence[str]) -> int:
            lowered = name.lower()
            return max((int(word in lowered) for word in words), default=0)

        accel_index = next(
            (i for i, name in enumerate(names) if sheet_score(name, ("acc", "加速", "线性"))),
            0,
        )
        gyro_index = next(
            (
                i
                for i, name in enumerate(names)
                if sheet_score(name, ("gyro", "角速", "陀螺"))
            ),
            1 if accel_index == 0 else 0,
        )
        if accel_index == gyro_index:
            raise DataPreparationError(
                "Cannot identify separate accelerometer and gyroscope sheets: {}".format(names)
            )

        accel_frame = pd.read_excel(book, sheet_name=accel_index, header=None)
        gyro_frame = pd.read_excel(book, sheet_name=gyro_index, header=None)
        accel_t, accel = _extract_time_signal(
            _numeric_table(accel_frame), fallback_sample_rate
        )
        gyro_t, gyro = _extract_time_signal(
            _numeric_table(gyro_frame), fallback_sample_rate
        )

        accel_indices = np.unique(accel_t, return_index=True)[1]
        gyro_indices = np.unique(gyro_t, return_index=True)[1]
        accel_t, accel = accel_t[np.sort(accel_indices)], accel[np.sort(accel_indices)]
        gyro_t, gyro = gyro_t[np.sort(gyro_indices)], gyro[np.sort(gyro_indices)]

        if not (np.all(np.diff(accel_t) > 0) and np.all(np.diff(gyro_t) > 0)):
            raise DataPreparationError("Non-monotonic timestamps in legacy XLS")

        start = max(float(accel_t[0]), float(gyro_t[0]))
        end = min(float(accel_t[-1]), float(gyro_t[-1]))
        mask = (accel_t >= start) & (accel_t <= end)
        aligned_t = accel_t[mask]
        if len(aligned_t) < 2:
            raise DataPreparationError("Accelerometer/gyroscope timestamps do not overlap")

        aligned_accel = accel[mask]
        aligned_gyro = np.column_stack(
            [np.interp(aligned_t, gyro_t, gyro[:, axis]) for axis in range(3)]
        )
        signal = np.concatenate((aligned_accel, aligned_gyro), axis=1)

    else:
        raise DataPreparationError("Unsupported spreadsheet extension: {}".format(suffix))

    if signal.ndim != 2 or signal.shape[1] != 6:
        raise DataPreparationError("Expected [time, 6] signal, got {}".format(signal.shape))
    if len(signal) < 2:
        raise DataPreparationError("A record must contain at least two valid numeric rows")
    if not np.isfinite(signal).all():
        raise DataPreparationError("Non-finite signal values remain after spreadsheet cleanup")

    return signal.astype(np.float32, copy=False)


def allocate_split_counts(
    pair_count: int, train_fraction: float, dev_fraction: float, test_fraction: float
) -> dict[str, int]:
    fractions = {
        "train": float(train_fraction),
        "dev": float(dev_fraction),
        "test": float(test_fraction),
    }
    if any(value <= 0.0 or value >= 1.0 for value in fractions.values()):
        raise DataPreparationError("All split fractions must be between 0 and 1")
    if not math.isclose(sum(fractions.values()), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise DataPreparationError("Train/dev/test fractions must sum to 1.0")

    raw = {name: pair_count * fraction for name, fraction in fractions.items()}
    counts = {name: int(math.floor(value)) for name, value in raw.items()}
    remainder = pair_count - sum(counts.values())
    order = sorted(
        fractions,
        key=lambda name: (raw[name] - counts[name], name == "train"),
        reverse=True,
    )
    for name in order[:remainder]:
        counts[name] += 1
    if any(counts[name] <= 0 for name in SPLIT_NAMES):
        raise DataPreparationError("Not enough unique pairs to populate all three splits")
    return counts


def split_pairs(
    pairs: Iterable[tuple[str, str]],
    *,
    seed: int = 42,
    train_fraction: float = 0.70,
    dev_fraction: float = 0.10,
    test_fraction: float = 0.20,
    min_train_pairs_per_subject: int = 20,
    min_train_subjects_per_character: int = 3,
    max_attempts: int = 20_000,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Assign complete subject-character pairs to disjoint splits.

    Every subject and every character must have at least the configured number
    of incident Train pairs. All trials belonging to a pair inherit that pair's
    split. The random seed and final pair lists are saved by the caller.
    """
    pair_list = sorted(set((str(subject), str(character)) for subject, character in pairs))
    if len(pair_list) < 3:
        raise DataPreparationError("At least three unique subject-character pairs are required")

    subjects = sorted({subject for subject, _ in pair_list})
    characters = sorted({character for _, character in pair_list})
    counts = allocate_split_counts(
        len(pair_list), train_fraction, dev_fraction, test_fraction
    )
    if min_train_pairs_per_subject < 1 or min_train_subjects_per_character < 1:
        raise DataPreparationError(
            "Train coverage constraints must be positive so every subject and character appears in Train"
        )
    if max_attempts < 1:
        raise DataPreparationError("max_attempts must be positive")
    minimum_train_edges = max(
        int(min_train_pairs_per_subject) * len(subjects),
        int(min_train_subjects_per_character) * len(characters),
    )
    if counts["train"] < minimum_train_edges:
        raise DataPreparationError(
            "Train split has {} pairs, but the requested coverage requires at least {}. "
            "Increase train_fraction or reduce the coverage constraints.".format(
                counts["train"], minimum_train_edges
            )
        )
    rng = np.random.default_rng(int(seed))
    for attempt in range(1, int(max_attempts) + 1):
        permutation = rng.permutation(len(pair_list))
        train_pairs = [pair_list[int(i)] for i in permutation[: counts["train"]]]
        dev_pairs = [pair_list[int(i)] for i in permutation[counts["train"] : counts["train"] + counts["dev"]]]
        test_pairs = [pair_list[int(i)] for i in permutation[counts["train"] + counts["dev"] :]]

        subject_train_counts = {subject: 0 for subject in subjects}
        character_train_counts = {character: 0 for character in characters}
        for subject, character in train_pairs:
            subject_train_counts[subject] += 1
            character_train_counts[character] += 1

        if min(subject_train_counts.values()) < int(min_train_pairs_per_subject):
            continue
        if min(character_train_counts.values()) < int(min_train_subjects_per_character):
            continue

        assignments: dict[str, str] = {}
        for split_name, split_pairs_list in (
            ("train", train_pairs),
            ("dev", dev_pairs),
            ("test", test_pairs),
        ):
            for subject, character in split_pairs_list:
                assignments["{}::{}".format(subject, character)] = split_name

        metadata = {
            "seed": int(seed),
            "fractions": {
                "train": float(train_fraction),
                "dev": float(dev_fraction),
                "test": float(test_fraction),
            },
            "pair_counts": counts,
            "assignment_attempt": attempt,
            "min_train_pairs_per_subject": int(min_train_pairs_per_subject),
            "min_train_subjects_per_character": int(min_train_subjects_per_character),
            "train_subject_pair_counts": subject_train_counts,
            "train_character_subject_counts": character_train_counts,
            "pairs": {
                "train": [list(pair) for pair in sorted(train_pairs)],
                "dev": [list(pair) for pair in sorted(dev_pairs)],
                "test": [list(pair) for pair in sorted(test_pairs)],
            },
        }
        return assignments, metadata

    raise DataPreparationError(
        "Could not construct a pair-disjoint split after {} attempts. "
        "Observed {} subjects, {} characters, {} unique pairs; requested Train "
        "coverage is at least {} pairs per subject and {} subjects per character. "
        "Inspect missing combinations or relax the constraints explicitly.".format(
            max_attempts,
            len(subjects),
            len(characters),
            len(pair_list),
            min_train_pairs_per_subject,
            min_train_subjects_per_character,
        )
    )


def fit_additive_length_model(
    rows: Sequence[Mapping[str, Any]], *, max_length: int
) -> dict[str, Any]:
    """Fit log1p(length) = intercept + subject effect + character effect on Train only."""
    train_rows = [row for row in rows if row["split"] == "train"]
    subjects = sorted({str(row["subject_id"]) for row in train_rows})
    characters = sorted({str(row["character_id"]) for row in train_rows})
    if len(train_rows) < 3 or not subjects or not characters:
        raise DataPreparationError("Insufficient Train rows for the length model")

    subject_reference = subjects[0]
    character_reference = characters[0]
    subject_effect_ids = subjects[1:]
    character_effect_ids = characters[1:]

    feature_count = 1 + len(subject_effect_ids) + len(character_effect_ids)
    design = np.zeros((len(train_rows), feature_count), dtype=np.float64)
    target = np.empty(len(train_rows), dtype=np.float64)

    for index, row in enumerate(train_rows):
        design[index, 0] = 1.0
        subject = str(row["subject_id"])
        character = str(row["character_id"])
        if subject != subject_reference:
            design[index, 1 + subject_effect_ids.index(subject)] = 1.0
        if character != character_reference:
            offset = 1 + len(subject_effect_ids)
            design[index, offset + character_effect_ids.index(character)] = 1.0
        target[index] = math.log1p(int(row["valid_length"]))

    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if int(rank) < feature_count:
        raise DataPreparationError(
            "Train subject-character graph is insufficient to identify the additive "
            "length effects (design rank {} < {}). Check pair coverage or use a "
            "simpler length baseline.".format(int(rank), feature_count)
        )
    residuals = target - design @ coefficients

    return {
        "schema_version": 1,
        "model_type": "two_factor_additive_log1p_length",
        "fit_split": "train",
        "target": "valid_length_in_time_points",
        "subject_ids": subjects,
        "character_ids": characters,
        "subject_reference": subject_reference,
        "character_reference": character_reference,
        "intercept": float(coefficients[0]),
        "subject_effects": {
            subject: float(coefficients[1 + index])
            for index, subject in enumerate(subject_effect_ids)
        },
        "character_effects": {
            character: float(coefficients[1 + len(subject_effect_ids) + index])
            for index, character in enumerate(character_effect_ids)
        },
        "residual_std_log1p": float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0,
        "train_min_length": int(min(int(row["valid_length"]) for row in train_rows)),
        "train_max_length": int(max(int(row["valid_length"]) for row in train_rows)),
        "prediction_clip_min": 1,
        "prediction_clip_max": int(max_length),
        "train_record_count": len(train_rows),
    }


def predict_length(
    model: Mapping[str, Any], subject_id: str, character_id: str
) -> int:
    """Predict an unobserved pair's effective point count using the Train-only model."""
    subjects = set(model["subject_ids"])
    characters = set(model["character_ids"])
    if subject_id not in subjects:
        raise DataPreparationError("Unknown subject for length prediction: {}".format(subject_id))
    if character_id not in characters:
        raise DataPreparationError(
            "Unknown character for length prediction: {}".format(character_id)
        )

    value = float(model["intercept"])
    value += float(model["subject_effects"].get(subject_id, 0.0))
    value += float(model["character_effects"].get(character_id, 0.0))
    prediction = int(round(math.expm1(value)))
    return max(
        int(model["prediction_clip_min"]),
        min(int(model["prediction_clip_max"]), prediction),
    )


def summarize_lengths(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Summarize lengths by split, subject, and character without fitting on held-out data."""
    groups: list[tuple[str, str, str, list[int]]] = []
    all_lengths = [int(row["valid_length"]) for row in rows]
    groups.append(("all", "all", "all", all_lengths))

    for split_name in SPLIT_NAMES:
        selected = [row for row in rows if row["split"] == split_name]
        groups.append(
            (split_name, "all", split_name, [int(row["valid_length"]) for row in selected])
        )

    for subject in sorted({str(row["subject_id"]) for row in rows}):
        selected = [row for row in rows if row["subject_id"] == subject]
        groups.append(
            ("all", "subject", subject, [int(row["valid_length"]) for row in selected])
        )

    for character in sorted({str(row["character_id"]) for row in rows}):
        selected = [row for row in rows if row["character_id"] == character]
        groups.append(
            ("all", "character", character, [int(row["valid_length"]) for row in selected])
        )

    summaries: list[dict[str, Any]] = []
    for scope, group_type, group_id, values in groups:
        if not values:
            continue
        array = np.asarray(values, dtype=np.float64)
        summaries.append(
            {
                "scope": scope,
                "group_type": group_type,
                "group_id": group_id,
                "count": int(len(array)),
                "mean": float(np.mean(array)),
                "std": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
                "min": int(np.min(array)),
                "p25": float(np.quantile(array, 0.25)),
                "median": float(np.median(array)),
                "p75": float(np.quantile(array, 0.75)),
                "max": int(np.max(array)),
            }
        )
    return summaries


def padded_length(max_valid_length: int, *, multiple: int = DEFAULT_INPUT_MULTIPLE) -> int:
    """Round up without truncation to a VAE/Flow-compatible input length."""
    if max_valid_length <= 0 or multiple <= 0:
        raise DataPreparationError("max_valid_length and multiple must be positive")
    return int(math.ceil(max_valid_length / multiple) * multiple)
