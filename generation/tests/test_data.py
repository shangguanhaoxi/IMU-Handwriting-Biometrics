from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from generation.data import (
    DataPreparationError,
    fit_additive_length_model,
    identify_character,
    padded_length,
    predict_length,
    read_six_axis_record,
    split_pairs,
)
from generation.dataset import (
    SequenceDataset,
    downsample_valid_mask,
    fit_channel_normalizer,
    normalize_and_pad,
)
from generation.prepare_data import prepare


class CharacterFilenameTests(unittest.TestCase):
    def test_exact_character_and_trial_suffixes(self) -> None:
        known = ["一", "明", "国"]
        self.assertEqual(identify_character("一", known), "一")
        self.assertEqual(identify_character("一_trial001", known), "一")
        self.assertEqual(identify_character("明-02", known), "明")
        self.assertEqual(identify_character("国（2）", known), "国")
        self.assertIsNone(identify_character("明天", known))
        self.assertIsNone(identify_character("unknown", known))


class ExcelReaderTests(unittest.TestCase):
    def test_xlsx_length_is_numeric_row_count_and_zero_rows_are_retained(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "一.xlsx"
            signal = np.arange(20 * 6, dtype=np.float32).reshape(20, 6)
            signal[-2:] = 0.0
            frame = pd.DataFrame(signal)
            frame.loc[20] = [None] * 6
            frame.to_excel(path, header=False, index=False)

            loaded = read_six_axis_record(path)
            self.assertEqual(loaded.shape, (20, 6))
            np.testing.assert_array_equal(loaded[-2:], np.zeros((2, 6), dtype=np.float32))

    def test_xlsx_requires_six_channels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "一.xlsx"
            pd.DataFrame(np.ones((10, 5))).to_excel(path, header=False, index=False)
            with self.assertRaises(DataPreparationError):
                read_six_axis_record(path)


class PairSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pairs = [
            (subject, character)
            for subject in ("A", "F", "lrx", "sg")
            for character in ("一", "人", "入", "口", "山", "水", "心", "明", "好", "林")
        ]

    def test_split_is_deterministic_disjoint_and_has_train_coverage(self) -> None:
        first, metadata = split_pairs(
            self.pairs,
            seed=17,
            train_fraction=0.70,
            dev_fraction=0.10,
            test_fraction=0.20,
            min_train_pairs_per_subject=4,
            min_train_subjects_per_character=2,
        )
        second, _ = split_pairs(
            self.pairs,
            seed=17,
            train_fraction=0.70,
            dev_fraction=0.10,
            test_fraction=0.20,
            min_train_pairs_per_subject=4,
            min_train_subjects_per_character=2,
        )
        self.assertEqual(first, second)
        self.assertEqual(metadata["pair_counts"], {"train": 28, "dev": 4, "test": 8})
        self.assertEqual(len(first), len(self.pairs))

        train = {pair for pair, split in first.items() if split == "train"}
        dev = {pair for pair, split in first.items() if split == "dev"}
        test = {pair for pair, split in first.items() if split == "test"}
        self.assertFalse(train & dev)
        self.assertFalse(train & test)
        self.assertFalse(dev & test)

        train_subjects = {pair.split("::")[0] for pair in train}
        train_characters = {pair.split("::")[1] for pair in train}
        for pair in dev | test:
            subject, character = pair.split("::")
            self.assertIn(subject, train_subjects)
            self.assertIn(character, train_characters)

    def test_invalid_fractions_are_rejected(self) -> None:
        with self.assertRaises(DataPreparationError):
            split_pairs(self.pairs, train_fraction=0.7, dev_fraction=0.2, test_fraction=0.2)


class LengthModelTests(unittest.TestCase):
    def test_length_model_fits_train_only_and_predicts_missing_pair(self) -> None:
        rows = []
        for subject in ("A", "F", "lrx"):
            for character in ("一", "人", "口", "山"):
                rows.append(
                    {
                        "subject_id": subject,
                        "character_id": character,
                        "valid_length": 100 + 10 * len(subject) + 5 * len(character),
                        "split": "train",
                    }
                )
        rows.append(
            {
                "subject_id": "A",
                "character_id": "山",
                "valid_length": 9999,
                "split": "test",
            }
        )
        model = fit_additive_length_model(rows, max_length=2000)
        self.assertEqual(model["fit_split"], "train")
        prediction = predict_length(model, "A", "山")
        self.assertGreater(prediction, 0)
        self.assertLess(prediction, 1000)
        self.assertEqual(padded_length(1001), 1008)
        with self.assertRaises(DataPreparationError):
            predict_length(model, "unknown", "山")




class VariableLengthDatasetPrimitiveTests(unittest.TestCase):
    def test_padding_maps_back_to_raw_zero_and_mask_tracks_valid_points(self) -> None:
        mean = np.asarray([2, 4, 6, 8, 10, 12], dtype=np.float32)
        std = np.asarray([2, 2, 2, 2, 2, 2], dtype=np.float32)
        raw = np.asarray([[2, 4, 6, 8, 10, 12], [4, 6, 8, 10, 12, 14]], dtype=np.float32)

        padded, mask = normalize_and_pad(
            raw,
            valid_length=2,
            target_length=16,
            mean=mean,
            std=std,
        )
        self.assertEqual(padded.shape, (6, 16))
        self.assertEqual(mask.shape, (16,))
        self.assertEqual(int(mask.sum()), 2)
        # A raw zero becomes -mean/std after per-channel z-score normalization.
        # The expected padding value is different for each of the six axes.
        expected_normalized_zero = (-mean / std)[:, None]
        np.testing.assert_allclose(
            padded[:, 2:],
            np.broadcast_to(expected_normalized_zero, (6, 14)),
        )
        recovered_padding = padded[:, 2:] * std[:, None] + mean[:, None]
        np.testing.assert_allclose(recovered_padding, np.zeros((6, 14)))

    def test_latent_mask_marks_partial_valid_block(self) -> None:
        mask = np.zeros(16, dtype=bool)
        mask[:6] = True
        latent = downsample_valid_mask(mask, factor=4)
        np.testing.assert_array_equal(latent, np.asarray([True, True, False, False]))

    def test_normalizer_uses_train_rows_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.xlsx"
            dev_path = root / "dev.xlsx"
            pd.DataFrame(np.ones((4, 6), dtype=np.float32) * 3).to_excel(
                train_path, header=False, index=False
            )
            pd.DataFrame(np.ones((4, 6), dtype=np.float32) * 300).to_excel(
                dev_path, header=False, index=False
            )
            rows = [
                {
                    "file_path": "train.xlsx",
                    "valid_length": 4,
                    "split": "train",
                },
                {
                    "file_path": "dev.xlsx",
                    "valid_length": 4,
                    "split": "dev",
                },
            ]
            stats = fit_channel_normalizer(rows, root)
            self.assertEqual(stats["fit_split"], "train")
            self.assertEqual(stats["valid_point_count"], 4)
            np.testing.assert_allclose(stats["mean"], np.full(6, 3.0))
            np.testing.assert_allclose(stats["std"], np.ones(6))




class SequenceDatasetTests(unittest.TestCase):
    def test_dataset_returns_signal_mask_and_latent_mask(self) -> None:
        import csv
        import hashlib
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / "excel"
            metadata_dir = root / "metadata"
            subject_dir = data_root / "A"
            subject_dir.mkdir(parents=True)
            metadata_dir.mkdir(parents=True)

            source = subject_dir / "一.xlsx"
            signal = np.arange(18, dtype=np.float32).reshape(3, 6)
            pd.DataFrame(signal).to_excel(source, header=False, index=False)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()

            manifest = {
                "sequence": {"model_input_length": 16},
                "dataset": {"subject_ids": ["A"], "character_ids": ["一"]},
            }
            normalizer = {
                "fit_split": "train",
                "mean": [0, 0, 0, 0, 0, 0],
                "std": [1, 1, 1, 1, 1, 1],
            }
            (metadata_dir / "dataset_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            (metadata_dir / "normalization.json").write_text(
                json.dumps(normalizer), encoding="utf-8"
            )
            with (metadata_dir / "sequence_lengths.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "sample_id",
                        "subject_id",
                        "character_id",
                        "file_path",
                        "valid_length",
                        "sha256",
                        "split",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "sample_id": "sample-1",
                        "subject_id": "A",
                        "character_id": "一",
                        "file_path": "A/一.xlsx",
                        "valid_length": 3,
                        "sha256": digest,
                        "split": "train",
                    }
                )

            dataset = SequenceDataset(
                data_root=data_root,
                metadata_dir=metadata_dir,
                split="train",
            )
            item = dataset[0]
            self.assertEqual(item["signal"].shape, (6, 16))
            self.assertEqual(item["mask"].shape, (16,))
            self.assertEqual(item["latent_mask"].shape, (4,))
            self.assertEqual(int(item["mask"].sum()), 3)
            np.testing.assert_array_equal(
                item["latent_mask"], np.asarray([True, False, False, False])
            )

    def test_dataset_rejects_changed_source_file(self) -> None:
        import csv
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / "excel"
            metadata_dir = root / "metadata"
            subject_dir = data_root / "A"
            subject_dir.mkdir(parents=True)
            metadata_dir.mkdir(parents=True)
            source = subject_dir / "一.xlsx"
            pd.DataFrame(np.ones((3, 6))).to_excel(source, header=False, index=False)

            (metadata_dir / "dataset_manifest.json").write_text(
                json.dumps(
                    {
                        "sequence": {"model_input_length": 16},
                        "dataset": {"subject_ids": ["A"], "character_ids": ["一"]},
                    }
                ),
                encoding="utf-8",
            )
            (metadata_dir / "normalization.json").write_text(
                json.dumps(
                    {
                        "fit_split": "train",
                        "mean": [0] * 6,
                        "std": [1] * 6,
                    }
                ),
                encoding="utf-8",
            )
            with (metadata_dir / "sequence_lengths.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "sample_id",
                        "subject_id",
                        "character_id",
                        "file_path",
                        "valid_length",
                        "sha256",
                        "split",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "sample_id": "sample-1",
                        "subject_id": "A",
                        "character_id": "一",
                        "file_path": "A/一.xlsx",
                        "valid_length": 3,
                        "sha256": "0" * 64,
                        "split": "train",
                    }
                )

            with self.assertRaises(DataPreparationError):
                SequenceDataset(
                    data_root=data_root,
                    metadata_dir=metadata_dir,
                    split="train",
                )




class PrepareIntegrationTests(unittest.TestCase):
    def test_prepare_writes_pair_split_length_model_and_train_normalizer(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / "excel"
            output_dir = root / "generation_data"
            subjects = ["A", "F", "lrx", "sg"]
            characters = ["一", "人", "入", "口", "山", "水", "心", "明", "好", "林"]

            for subject_index, subject in enumerate(subjects):
                subject_dir = data_root / subject
                subject_dir.mkdir(parents=True)
                for character_index, character in enumerate(characters):
                    values = np.full(
                        (8, 6),
                        fill_value=float(subject_index * 10 + character_index + 1),
                        dtype=np.float32,
                    )
                    pd.DataFrame(values).to_excel(
                        subject_dir / (character + ".xlsx"),
                        header=False,
                        index=False,
                    )

            character_config = root / "imu_split_config.json"
            character_config.write_text(
                json.dumps(
                    {
                        "train_characters": characters[:6],
                        "val_characters": characters[6:8],
                        "test_characters": characters[8:],
                        "active_subjects": subjects,
                        "retired_duplicate_subjects": {},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            report = prepare(
                data_path=data_root,
                character_config_path=character_config,
                output_dir=output_dir,
                seed=42,
                train_fraction=0.70,
                dev_fraction=0.10,
                test_fraction=0.20,
                min_train_pairs_per_subject=4,
                min_train_subjects_per_character=2,
            )

            self.assertEqual(report["valid_records"], 40)
            self.assertEqual(report["unique_pairs"], 40)
            self.assertEqual(report["pair_counts"], {"train": 28, "dev": 4, "test": 8})
            self.assertEqual(report["model_input_length"], 16)
            self.assertTrue((output_dir / "sequence_lengths.csv").is_file())
            self.assertTrue((output_dir / "generation_split.json").is_file())
            self.assertTrue((output_dir / "length_model_train.json").is_file())
            self.assertTrue((output_dir / "normalization.json").is_file())

            split = json.loads((output_dir / "generation_split.json").read_text())
            normalizer = json.loads((output_dir / "normalization.json").read_text())
            manifest = json.loads((output_dir / "dataset_manifest.json").read_text())
            self.assertEqual(split["pair_counts"], {"train": 28, "dev": 4, "test": 8})
            self.assertEqual(normalizer["fit_split"], "train")
            self.assertEqual(manifest["sequence"]["input_length_multiple"], 16)
            self.assertFalse(any(output_dir.glob("*.npy")))
            self.assertFalse(any(output_dir.glob("*.npz")))


if __name__ == "__main__":
    unittest.main()
