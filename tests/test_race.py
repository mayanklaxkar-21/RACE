import os
import unittest
import pandas as pd
from ml_engine import (
    DEFAULT_DATASET_CSV,
    DEFAULT_LAPS_CSV,
    fit_fastf1_tyre_regression,
    compare_all_models_on_input,
    generate_grid_sensitivity_curves,
    predict_fastf1_podium_probabilities,
    train_podium_models,
)


class TestFastF1RACEML(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.assertTrue(os.path.exists(DEFAULT_DATASET_CSV), "Bundled dataset CSV is missing")
        cls.assertTrue(os.path.exists(DEFAULT_LAPS_CSV), "Bundled laps CSV is missing")
        cls.dataset_df = pd.read_csv(DEFAULT_DATASET_CSV)
        cls.laps_df = pd.read_csv(DEFAULT_LAPS_CSV)
        first_event = cls.dataset_df["Event"].iloc[0]
        cls.sample_race_df = cls.dataset_df[cls.dataset_df["Event"] == first_event].copy()
        cls.ml_results = train_podium_models(cls.dataset_df)

    def test_dataset_schema_and_size(self):
        self.assertGreaterEqual(len(self.dataset_df), 100)
        for col in ["Event", "Driver", "GridPosition", "PodiumFinish"]:
            self.assertIn(col, self.dataset_df.columns)

    def test_grouped_validation_and_metrics(self):
        self.assertIn("StratifiedGroupKFold", self.ml_results["split_strategy"])
        self.assertGreaterEqual(len(self.ml_results["test_events"]), 1)

        for m_name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
            self.assertIn(m_name, self.ml_results["models"])
            metrics = self.ml_results["metrics"][m_name]
            for key in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "Log Loss", "CV ROC-AUC"]:
                self.assertIn(key, metrics)
            self.assertIsInstance(metrics["TrainingSamples"], int)
            self.assertIsInstance(metrics["TestSamples"], int)

        feat_df = self.ml_results["feature_importances"]["Random Forest"]
        self.assertGreater(len(feat_df), 3)

    def test_model_comparison_and_sensitivity(self):
        models_dict = self.ml_results["models"]
        sample_input = pd.DataFrame([{
            "GridPosition": 1,
            "FastestLapTimeSec": 91.4,
            "Consistency_Std": 0.45,
            "TopSpeed_ST": 329.5,
            "StartingCompound": "MEDIUM",
        }])

        probs = compare_all_models_on_input(sample_input, models_dict)
        for m_name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
            self.assertIn(m_name, probs)
            self.assertGreaterEqual(probs[m_name], 0.0)
            self.assertLessEqual(probs[m_name], 100.0)

        base = {
            "FastestLapTimeSec": 91.5,
            "Consistency_Std": 0.50,
            "TopSpeed_ST": 328.0,
            "StartingCompound": "MEDIUM",
        }
        curves = generate_grid_sensitivity_curves(models_dict, base)
        self.assertEqual(len(curves), 20)
        for m_name in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
            self.assertIn(m_name, curves.columns)

    def test_grid_prediction(self):
        pipeline = self.ml_results["models"]["Random Forest"]
        predictions = predict_fastf1_podium_probabilities(self.sample_race_df, pipeline)
        self.assertEqual(len(predictions), len(self.sample_race_df))
        self.assertIn("PodiumProbability", predictions.columns)
        self.assertIn("PredictedFinishRank", predictions.columns)

    def test_tyre_regression_honest_reporting(self):
        tyre_results = fit_fastf1_tyre_regression(self.laps_df)
        for compound in ["SOFT", "MEDIUM", "HARD"]:
            self.assertIn(compound, tyre_results)
            info = tyre_results[compound]
            self.assertIn("insufficient_data", info)
            self.assertIn("sample_count", info)
            if not info["insufficient_data"]:
                self.assertGreater(info["intercept"], 0.0)
                self.assertGreaterEqual(info["sample_count"], 10)

    def test_tyre_regression_flags_insufficient_data(self):
        tiny_laps = pd.DataFrame({
            "LapNumber": [1, 2, 3],
            "LapTimeSec": [95.0, 95.2, 95.4],
            "Compound": ["SOFT", "SOFT", "SOFT"],
            "TyreLife": [1, 2, 3],
        })
        res = fit_fastf1_tyre_regression(tiny_laps)
        self.assertTrue(res["SOFT"]["insufficient_data"])
        self.assertEqual(res["SOFT"]["sample_count"], 3)
        self.assertTrue(res["MEDIUM"]["insufficient_data"])
        self.assertTrue(res["HARD"]["insufficient_data"])


if __name__ == "__main__":
    unittest.main()
