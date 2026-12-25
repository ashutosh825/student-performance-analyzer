import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd

from model import FEATURES, categorize, load_data, predict, train


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.model, cls.report = train(cls.data)

    def test_dataset(self):
        self.assertEqual(len(self.data), 1000)
        self.assertFalse(self.data.isna().any().any())

    def test_same_split_metrics(self):
        self.assertEqual(self.report["train_samples"], 800)
        self.assertEqual(self.report["test_samples"], 200)
        forest = self.report["models"]["random_forest"]
        baseline = self.report["models"]["mean_baseline"]
        self.assertLess(forest["rmse"], baseline["rmse"])
        self.assertGreater(forest["r2"], 0)

    def test_inference_feature_names(self):
        self.assertEqual(list(self.model.feature_names_in_), FEATURES)
        score, category = predict(self.model, [4, 80, 65, 75, 7])
        self.assertTrue(0 <= score <= 100)
        self.assertEqual(category, categorize(score))

    def test_boundaries(self):
        for value, expected in [(0, "Needs Improvement"), (49.99, "Needs Improvement"), (50, "Average"), (70, "Good"), (85, "Excellent"), (100, "Excellent")]:
            with self.subTest(value=value):
                self.assertEqual(categorize(value), expected)

    def test_input_validation(self):
        for invalid in ([4, 101, 65, 75, 7], [4, 80, 65, 75], [float("nan"), 80, 65, 75, 7]):
            with self.subTest(values=invalid):
                with self.assertRaises(ValueError):
                    predict(self.model, invalid)

    def test_bad_dataset(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.csv"
            pd.DataFrame({"missing": [1]}).to_csv(p, index=False)
            with self.assertRaises(ValueError):
                load_data(p)

    def test_joblib_round_trip(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.pkl"
            joblib.dump(self.model, p)
            self.assertEqual(predict(self.model, [4, 80, 65, 75, 7]), predict(joblib.load(p), [4, 80, 65, 75, 7]))

if __name__ == "__main__":
    unittest.main()
