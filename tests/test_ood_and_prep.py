"""
test_ood_and_prep.py — Offline CI-safe unit tests for ood_eval.py and V6 anti-shortcut dataset helpers.
"""

from __future__ import annotations

import os
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "training_scripts_backup"))

import ood_eval
import prepare_dataset_v4


class TestOODEvalSuite(unittest.TestCase):
    """Verify OOD benchmark suite balance and pure-Python scoring math."""

    def test_build_ood_suite_balanced_and_complete(self):
        suite = ood_eval.build_ood_suite()
        self.assertEqual(len(suite), 72)
        n_real = sum(1 for r in suite if r["label"] == 0)
        n_fake = sum(1 for r in suite if r["label"] == 1)
        self.assertEqual(n_real, 36)
        self.assertEqual(n_fake, 36)

        cats = {r["category"] for r in suite}
        expected_cats = {
            "ood_neutral_real",
            "ood_neutral_fake",
            "ood_sensational_real",
            "ood_sensational_fake",
            "ood_minimal_pair_real",
            "ood_minimal_pair_fake",
            "ood_indic_clean_real",
            "ood_indic_clean_fake",
        }
        self.assertEqual(cats, expected_cats)

        pair_ids = {r["pair_id"] for r in suite if "pair_id" in r}
        self.assertEqual(len(pair_ids), 10)

    def test_score_ood_predictions_perfect_and_inverted(self):
        y = [0, 0, 1, 1]
        perfect = ood_eval.score_ood_predictions(y, [0.05, 0.10, 0.95, 0.90], [0, 0, 1, 1])
        self.assertEqual(perfect["accuracy"], 1.0)
        self.assertEqual(perfect["f1_macro"], 1.0)
        self.assertEqual(perfect["roc_auc"], 1.0)
        self.assertEqual(perfect["errors_total"], 0)
        self.assertEqual(perfect["high_conf_errors_ge90"], 0)
        self.assertEqual(perfect["confusion_matrix"], [[2, 0], [0, 2]])

        inverted = ood_eval.score_ood_predictions(y, [0.95, 0.92, 0.05, 0.08], [1, 1, 0, 0])
        self.assertEqual(inverted["accuracy"], 0.0)
        self.assertEqual(inverted["roc_auc"], 0.0)
        self.assertEqual(inverted["errors_total"], 4)
        self.assertEqual(inverted["high_conf_errors_ge90"], 4)

    def test_score_ood_predictions_tie_aware_auc_and_empty(self):
        tied = ood_eval.score_ood_predictions([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5], [1, 1, 1, 1])
        self.assertEqual(tied["roc_auc"], 0.5)
        self.assertEqual(tied["accuracy"], 0.5)

        empty = ood_eval.score_ood_predictions([], [], [])
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["roc_auc"])


class TestV6AntiShortcutDatasetHelpers(unittest.TestCase):
    """Verify corpus artifact scrubbing, Indic boilerplate stripping, and style counterfactuals."""

    def test_clean_text_strips_tabloid_and_wire_shortcuts(self):
        raw = "BREAKING: WASHINGTON (Reuters) - Senate approves budget [Video] h/t Gateway Pundit Via: Daily Mail Getty Images"
        cleaned = prepare_dataset_v4.clean_text(raw)
        self.assertNotIn("WASHINGTON", cleaned)
        self.assertNotIn("Reuters", cleaned)
        self.assertNotIn("[Video]", cleaned)
        self.assertNotIn("Gateway Pundit", cleaned)
        self.assertNotIn("Daily Mail", cleaned)
        self.assertNotIn("Getty Images", cleaned)
        self.assertEqual(cleaned, "Senate approves budget")

        # Normal English usage of "via" without colon must be preserved
        normal = "Commuters traveled via train to the city center."
        self.assertEqual(prepare_dataset_v4.clean_text(normal), normal)

    def test_clean_indic_factcheck_text_strips_debunking_boilerplate(self):
        telugu = "వైరల్ స్క్రీన్ షాట్ ఫోటోషాప్ అని బూమ్ కనుగొంది. పోస్ట్ చూడటానికి ఇక్కడ క్లిక్ చేయండి. ట్యాగ్ ఫాక్ట్స్"
        cleaned_te = prepare_dataset_v4.clean_indic_factcheck_text(telugu)
        self.assertNotIn("బూమ్ కనుగొంది", cleaned_te)
        self.assertNotIn("పోస్ట్ చూడటానికి ఇక్కడ క్లిక్ చేయండి", cleaned_te)
        self.assertNotIn("ట్యాగ్ ఫాక్ట్స్", cleaned_te)

        hindi = "बूम ने पाया कि वायरल दावा गलत है। फैक्ट चेक: यह भी पढ़ें।"
        cleaned_hi = prepare_dataset_v4.clean_indic_factcheck_text(hindi)
        self.assertNotIn("बूम ने पाया", cleaned_hi)
        self.assertNotIn("फैक्ट चेक", cleaned_hi)
        self.assertNotIn("यह भी पढ़ें", cleaned_hi)

    def test_style_counterfactual_generators(self):
        real_orig = "The central bank kept interest rates unchanged after its quarterly meeting."
        sens = prepare_dataset_v4._sensationalize_real_text(real_orig, seed=7)
        self.assertTrue(sens.endswith("!!"))
        self.assertNotEqual(sens, real_orig)
        self.assertIn("bank", sens.lower())

        fake_orig = "SHOCKING!! SECRET LEAKED DOCUMENTS prove government HIDING giant asteroid!!"
        calm = prepare_dataset_v4._neutralize_fake_text(fake_orig)
        self.assertNotIn("SHOCKING", calm)
        self.assertNotIn("!!", calm)
        self.assertNotIn("SECRET", calm)
        self.assertTrue(calm[0].isupper())
        self.assertTrue(calm.endswith("."))


if __name__ == "__main__":
    unittest.main()
