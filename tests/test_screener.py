import unittest

import pandas as pd

from screener import contains_term, score_resume, train_and_evaluate


class ScoringTests(unittest.TestCase):
    def test_required_term_uses_word_boundaries(self):
        self.assertTrue(contains_term("Experienced with Python and SQL", "Python"))
        self.assertFalse(contains_term("Experience with PyTorch", "Python"))

    def test_baseline_exposes_term_coverage_and_missing_terms(self):
        result = score_resume(
            "Python engineer with SQL experience",
            "Built Python services",
            required_terms=["Python", "SQL"],
        )
        self.assertEqual(result["coverage"], 50.0)
        self.assertEqual(result["matched_terms"], ["Python"])
        self.assertEqual(result["missing_terms"], ["SQL"])
        self.assertGreater(result["score"], 0)

    def test_model_evaluation_returns_holdout_metrics_and_fitted_model(self):
        rows = []
        for index in range(12):
            label = index % 2
            rows.append(
                {
                    "job_description": "Python data engineer SQL pipelines",
                    "resume_text": "Python SQL pipelines" if label else "Retail cashier customer service",
                    "label": label,
                }
            )
        metrics, model = train_and_evaluate(pd.DataFrame(rows))
        self.assertEqual(metrics["test_examples"], 3)
        self.assertEqual(len(metrics["confusion_matrix"]), 2)
        self.assertEqual(len(model.predict_proba(["Job description: Python\nResume: Python"])[0]), 2)


if __name__ == "__main__":
    unittest.main()