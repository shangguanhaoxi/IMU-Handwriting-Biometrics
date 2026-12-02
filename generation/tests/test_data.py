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


if __name__ == "__main__":
    unittest.main()
