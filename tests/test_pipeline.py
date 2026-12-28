"""Run from the project root: python -m unittest"""

import io
import unittest

import pandas as pd

from modules.data_loader import load_dataset
from modules.error_detector import detect_errors
from modules.errors import DatasetLoadError
from modules.repair_engine import repair_dataset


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

class Outliers(unittest.TestCase):
    def test_rare_flag_values_are_not_outliers(self):
        for yes, no in ((True, False), (1, 0)):
            df = pd.DataFrame({"v": range(40), "flag": [yes] * 2 + [no] * 38})
            self.assertEqual(detect_errors(df)["outliers"]["rows_flagged"], 0)
            self.assertEqual(int(repair_dataset(df)["flag"].sum()), 2)


if __name__ == "__main__":
    unittest.main()
