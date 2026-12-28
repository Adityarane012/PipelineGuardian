"""Run from the project root: python -m unittest"""

import io
import unittest

import pandas as pd

from modules.data_loader import load_dataset
from modules.error_detector import detect_errors
from modules.errors import DatasetLoadError
from modules.repair_engine import repair_dataset, replaced_values


class SampleDataset(unittest.TestCase):
    def test_repair_clears_the_problems_the_scan_reports(self):
        raw = load_dataset("data/sample_broken_dataset.csv")
        clean = repair_dataset(raw)
        self.assertEqual(detect_errors(raw)["duplicate_rows"], 1)
        self.assertEqual(int(clean.isna().sum().sum()), 0)
        self.assertEqual(int(clean.duplicated().sum()), 0)
        self.assertNotIn("Henry", set(clean["name"]))  # age 999
        self.assertTrue(pd.api.types.is_numeric_dtype(clean["score"]))


class Loading(unittest.TestCase):
    def test_empty_upload_is_refused(self):
        with self.assertRaises(DatasetLoadError):
            load_dataset(io.BytesIO(b""))


class Coercion(unittest.TestCase):
    def test_mostly_text_column_keeps_its_text(self):
        codes = ["1", "2", "3", "A-4", "B-5", "C-6", "D-7", "E-8"]
        clean = repair_dataset(pd.DataFrame({"code": codes, "n": range(8)}))
        self.assertEqual(list(clean["code"]), codes)

class NothingLostUnannounced(unittest.TestCase):
    def test_a_half_text_column_is_left_alone(self):
        values = [str(i) for i in range(51)] + [f"C-{i}" for i in range(49)]
        clean = repair_dataset(pd.DataFrame({"code": values, "n": range(100)}))
        self.assertEqual(list(clean["code"]), values)

    def test_replaced_text_is_listed_before_repair(self):
        raw = load_dataset("data/sample_broken_dataset.csv")
        self.assertEqual(replaced_values(raw), {"score": ["bad", "invalid"]})


class Outliers(unittest.TestCase):
    def test_rare_flag_values_are_not_outliers(self):
        for yes, no in ((True, False), (1, 0)):
            df = pd.DataFrame({"v": range(40), "flag": [yes] * 2 + [no] * 38})
            self.assertEqual(detect_errors(df)["outliers"]["rows_flagged"], 0)
            self.assertEqual(int(repair_dataset(df)["flag"].sum()), 2)

    def test_rare_codes_and_small_counts_are_kept(self):
        for common, rare in ((1, 2), (1, -1), (0, 3)):
            df = pd.DataFrame({"v": range(40), "c": [common] * 38 + [rare] * 2})
            self.assertEqual(detect_errors(df)["outliers"]["rows_flagged"], 0)
            self.assertEqual(len(repair_dataset(df)), 40)

    def test_detection_and_repair_check_the_same_columns(self):
        # 70% numbers: text, so neither step may judge it for outliers
        mixed = [str(i) for i in range(13)] + ["99999"] + ["x"] * 6
        df = pd.DataFrame({"m": mixed, "n": range(20)})
        self.assertNotIn("m", detect_errors(df)["outliers"]["by_column"])
        self.assertEqual(len(repair_dataset(df)), 20)


if __name__ == "__main__":
    unittest.main()
