"""
test_retrain.py — Unit tests for the Retraining module (Phase 7).

Tests feedback dataset preparation, validation gate logic, and retrain flow.
Uses mocks to avoid actual model loading/training in tests.
"""

import json
import os
import sys
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import retrain


# ══════════════════════════════════════════════════════════════════════════════
# FEEDBACK DATASET TESTS
# ══════════════════════════════════════════════════════════════════════════════


@unittest.skipUnless(retrain.torch is not None, "PyTorch not installed")
class TestFeedbackDataset(unittest.TestCase):
    """Test conversion of feedback entries to training dataset."""

    def _make_tokenizer_mock(self):
        """Create a mock tokenizer that returns properly shaped tensors."""
        import torch

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.ones(1, 512, dtype=torch.long),
            "attention_mask": torch.ones(1, 512, dtype=torch.long),
        }
        return mock_tokenizer

    def test_agree_uses_original_verdict(self):
        """Agree feedback should use original_verdict as label."""
        entries = [
            {
                "feedback_type": "agree",
                "content_text": "The stock market rose today.",
                "original_verdict": "REAL",
                "corrected_verdict": None,
            },
        ]
        ds = retrain.FeedbackDataset(entries, self._make_tokenizer_mock())
        self.assertEqual(len(ds), 1)
        self.assertEqual(ds.labels[0], 0)  # REAL → 0

    def test_disagree_uses_corrected_verdict(self):
        """Disagree feedback should use corrected_verdict as label."""
        entries = [
            {
                "feedback_type": "disagree",
                "content_text": "Aliens landed in New York.",
                "original_verdict": "REAL",
                "corrected_verdict": "FAKE",
            },
        ]
        ds = retrain.FeedbackDataset(entries, self._make_tokenizer_mock())
        self.assertEqual(len(ds), 1)
        self.assertEqual(ds.labels[0], 1)  # FAKE → 1

    def test_disagree_without_correction_skipped(self):
        """Negative/disagree feedback missing corrected_verdict must be discarded."""
        entries = [
            {
                "feedback_type": "disagree",
                "content_text": "Aliens landed in New York.",
                "original_verdict": "REAL",
                "corrected_verdict": None,
            },
            {
                "feedback_type": "negative",
                "content_text": "Another disagree without correction.",
                "original_verdict": "FAKE",
                "corrected_verdict": "",
            },
        ]
        ds = retrain.FeedbackDataset(entries, self._make_tokenizer_mock())
        self.assertEqual(len(ds), 0)

    def test_empty_text_skipped(self):
        """Entries with empty/None content_text should be skipped."""
        entries = [
            {"feedback_type": "agree", "content_text": "", "original_verdict": "REAL", "corrected_verdict": None},
            {"feedback_type": "agree", "content_text": None, "original_verdict": "REAL", "corrected_verdict": None},
        ]
        ds = retrain.FeedbackDataset(entries, self._make_tokenizer_mock())
        self.assertEqual(len(ds), 0)

    def test_unverified_verdict_skipped(self):
        """UNVERIFIED/MIXED verdicts should be skipped (can't train on these)."""
        entries = [
            {"feedback_type": "agree", "content_text": "Test text.", "original_verdict": "UNVERIFIED", "corrected_verdict": None},
            {"feedback_type": "agree", "content_text": "Test text.", "original_verdict": "MIXED", "corrected_verdict": None},
        ]
        ds = retrain.FeedbackDataset(entries, self._make_tokenizer_mock())
        self.assertEqual(len(ds), 0)

    def test_mixed_entries(self):
        """Mix of valid and invalid entries — only valid should remain."""
        entries = [
            {"feedback_type": "agree", "content_text": "Valid real text.", "original_verdict": "REAL", "corrected_verdict": None},
            {"feedback_type": "disagree", "content_text": "Corrected fake text.", "original_verdict": "REAL", "corrected_verdict": "FAKE"},
            {"feedback_type": "agree", "content_text": "", "original_verdict": "REAL", "corrected_verdict": None},  # skip
            {"feedback_type": "agree", "content_text": "Unverified text.", "original_verdict": "UNVERIFIED", "corrected_verdict": None},  # skip
        ]
        ds = retrain.FeedbackDataset(entries, self._make_tokenizer_mock())
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.labels[0], 0)  # REAL → 0
        self.assertEqual(ds.labels[1], 1)  # FAKE → 1

    def test_label_map(self):
        """Verify label map constants."""
        self.assertEqual(retrain.FeedbackDataset.LABEL_MAP["REAL"], 0)
        self.assertEqual(retrain.FeedbackDataset.LABEL_MAP["FAKE"], 1)

    def test_getitem_returns_correct_shape(self):
        """Dataset __getitem__ should return properly shaped tensors."""
        import torch

        entries = [
            {"feedback_type": "agree", "content_text": "Test text for shape check.", "original_verdict": "REAL", "corrected_verdict": None},
        ]
        ds = retrain.FeedbackDataset(entries, self._make_tokenizer_mock())
        item = ds[0]
        self.assertEqual(item["input_ids"].shape, (512,))
        self.assertEqual(item["attention_mask"].shape, (512,))
        self.assertEqual(item["label"].shape, ())
        self.assertEqual(item["label"].item(), 0)


# ══════════════════════════════════════════════════════════════════════════════
# RUN_RETRAIN FLOW TESTS
# ══════════════════════════════════════════════════════════════════════════════


class TestRunRetrain(unittest.TestCase):
    """Test the main retrain flow with mocks."""

    def test_empty_feedback_returns_skipped(self):
        """No feedback → skipped (or unavailable if no torch)."""
        result = retrain.run_retrain([])
        self.assertIn(result["status"], ("skipped", "unavailable"))

    @unittest.skipUnless(retrain.torch is not None, "PyTorch not installed")
    def test_too_few_valid_samples(self):
        """Not enough valid REAL/FAKE entries → skipped."""
        entries = [
            {"feedback_type": "agree", "content_text": "Test.", "original_verdict": "UNVERIFIED", "corrected_verdict": None},
        ] * 10  # All UNVERIFIED → 0 valid samples
        with patch("transformers.AutoTokenizer") as mock_tok_cls:
            import torch
            mock_tok = MagicMock()
            mock_tok.return_value = {
                "input_ids": torch.ones(1, 512, dtype=torch.long),
                "attention_mask": torch.ones(1, 512, dtype=torch.long),
            }
            mock_tok_cls.from_pretrained.return_value = mock_tok
            result = retrain.run_retrain(entries)
        self.assertEqual(result["status"], "skipped")
        self.assertIn("Too few", result["reason"])
        self.assertIn("unprocessable_ids", result)

    def test_single_class_batch_skipped_to_prevent_collapse(self):
        """A feedback batch with only FAKE labels must be skipped to avoid single-class collapse."""
        import torch
        entries = [
            {
                "id": i,
                "content_text": f"Fake sample claim number {i}",
                "feedback_type": "positive",
                "original_verdict": "FAKE",
            }
            for i in range(6)
        ]
        with patch("transformers.AutoTokenizer") as mock_tok_cls:
            mock_tok = MagicMock()
            mock_tok.return_value = {
                "input_ids": torch.ones(1, 512, dtype=torch.long),
                "attention_mask": torch.ones(1, 512, dtype=torch.long),
            }
            mock_tok_cls.from_pretrained.return_value = mock_tok
            result = retrain.run_retrain(entries)
        self.assertEqual(result["status"], "skipped")
        self.assertIn("single class", result["reason"].lower())


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION GATE TESTS
# ══════════════════════════════════════════════════════════════════════════════


@unittest.skipUnless(retrain.torch is not None, "PyTorch not installed")
class TestEvaluate(unittest.TestCase):
    """Test the _evaluate helper."""

    def test_perfect_accuracy(self):
        """All predictions correct → 1.0."""
        import torch

        # Mock model that always predicts class 0
        model = MagicMock()
        model.eval = MagicMock()
        model.train = MagicMock()

        logits = torch.tensor([[2.0, -1.0]] * 4)
        model.return_value = MagicMock(logits=logits)

        class MockLoader:
            def __iter__(self):
                yield {
                    "input_ids": torch.ones(4, 512, dtype=torch.long),
                    "attention_mask": torch.ones(4, 512, dtype=torch.long),
                    "label": torch.zeros(4, dtype=torch.long),
                }

        acc = retrain._evaluate(model, MockLoader(), torch.device("cpu"))
        self.assertEqual(acc, 1.0)

    def test_half_accuracy(self):
        """Half correct predictions → 0.5."""
        import torch

        model = MagicMock()
        model.eval = MagicMock()
        model.train = MagicMock()

        # Model predicts class 0 for all
        logits = torch.tensor([[2.0, -1.0]] * 4)
        model.return_value = MagicMock(logits=logits)

        class MockLoader:
            def __iter__(self):
                yield {
                    "input_ids": torch.ones(4, 512, dtype=torch.long),
                    "attention_mask": torch.ones(4, 512, dtype=torch.long),
                    "label": torch.tensor([0, 0, 1, 1], dtype=torch.long),  # 2 correct, 2 wrong
                }

        acc = retrain._evaluate(model, MockLoader(), torch.device("cpu"))
        self.assertEqual(acc, 0.5)

    def test_empty_loader(self):
        """No data → 0.0."""
        import torch

        model = MagicMock()
        model.eval = MagicMock()
        model.train = MagicMock()

        class EmptyLoader:
            def __iter__(self):
                return iter([])

        acc = retrain._evaluate(model, EmptyLoader(), torch.device("cpu"))
        self.assertEqual(acc, 0.0)


# ══════════════════════════════════════════════════════════════════════════════
# TEMPERATURE CALIBRATION TESTS
# ══════════════════════════════════════════════════════════════════════════════


@unittest.skipUnless(retrain.torch is not None, "PyTorch not installed")
class TestCalibrateTemperature(unittest.TestCase):
    """Test temperature re-calibration."""

    def test_calibration_returns_positive_float(self):
        """Calibrated temperature should be a positive float."""
        import torch

        model = MagicMock()
        model.eval = MagicMock()

        # Simulate logits and labels
        logits = torch.tensor([[2.0, -1.0], [1.5, -0.5], [-1.0, 2.0], [-0.5, 1.5]])
        labels = torch.tensor([0, 0, 1, 1])
        model.return_value = MagicMock(logits=logits)

        class MockLoader:
            def __iter__(self):
                yield {
                    "input_ids": torch.ones(4, 512, dtype=torch.long),
                    "attention_mask": torch.ones(4, 512, dtype=torch.long),
                    "label": labels,
                }

        temp = retrain._calibrate_temperature(model, MockLoader(), torch.device("cpu"))
        self.assertGreater(temp, 0.0)
        self.assertLess(temp, 5.0)  # Should be in reasonable range


# ══════════════════════════════════════════════════════════════════════════════
# CACHE / DATABASE INTEGRATION TESTS
# ══════════════════════════════════════════════════════════════════════════════


class TestCacheClearAll(unittest.TestCase):
    """Test that cache.clear_all() works against an isolated temporary database."""

    def setUp(self):
        import tempfile
        import uuid
        import database
        self._orig_db_path = database.DB_PATH
        self._tmp_db = os.path.join(tempfile.gettempdir(), f"fnds_retrain_cache_{uuid.uuid4().hex[:8]}.db")
        database.DB_PATH = self._tmp_db
        database.init_db()

    def tearDown(self):
        import database
        database.DB_PATH = self._orig_db_path
        for suffix in ("", "-wal", "-shm"):
            p = self._tmp_db + suffix
            if os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    def test_clear_all_exists(self):
        """cache module should have clear_all function."""
        import cache
        self.assertTrue(hasattr(cache, "clear_all"))
        self.assertTrue(callable(cache.clear_all))

    def test_clear_all_returns_int(self):
        """clear_all should return an integer (count of deleted entries)."""
        import cache
        result = cache.clear_all()
        self.assertIsInstance(result, int)
        self.assertGreaterEqual(result, 0)


class TestDatabaseClearAllCache(unittest.TestCase):
    """Test that database.clear_all_cache() works against an isolated temporary database."""

    def setUp(self):
        import tempfile
        import uuid
        import database
        self._orig_db_path = database.DB_PATH
        self._tmp_db = os.path.join(tempfile.gettempdir(), f"fnds_retrain_dbcache_{uuid.uuid4().hex[:8]}.db")
        database.DB_PATH = self._tmp_db
        database.init_db()

    def tearDown(self):
        import database
        database.DB_PATH = self._orig_db_path
        for suffix in ("", "-wal", "-shm"):
            p = self._tmp_db + suffix
            if os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    def test_clear_all_cache_exists(self):
        """database module should have clear_all_cache function."""
        import database
        self.assertTrue(hasattr(database, "clear_all_cache"))
        self.assertTrue(callable(database.clear_all_cache))

    def test_clear_all_cache_returns_int(self):
        """clear_all_cache should return an integer."""
        import database
        result = database.clear_all_cache()
        self.assertIsInstance(result, int)


@unittest.skipUnless(retrain.torch is not None, "PyTorch not installed")
class TestMultilingualDualModelRetraining(unittest.TestCase):
    """P2.2 tests for language-aware dual-model feedback retraining (RoBERTa + XLM-RoBERTa)."""

    def test_partition_feedback_by_language(self):
        entries = [
            {"content_text": "NASA confirmed the Artemis launch window.", "feedback_type": "agree", "original_verdict": "REAL"},
            {"content_text": "भारत सरकार ने नई शिक्षा नीति की घोषणा की।", "feedback_type": "agree", "original_verdict": "REAL"},
            {"content_text": "Kya ye viral video sach hai ya farzi khabar hai?", "feedback_type": "disagree", "corrected_verdict": "FAKE"},
        ]
        en, multi = retrain.partition_feedback_by_language(entries)
        self.assertEqual(len(en), 1)
        self.assertEqual(len(multi), 2)

    def test_freeze_backbone_unfreeze_head_supports_xlm_and_roberta(self):
        import torch.nn as nn

        class FakeXLM(nn.Module):
            base_model_prefix = "roberta"
            def __init__(self):
                super().__init__()
                self.roberta = nn.Linear(8, 8)
                self.classifier = nn.Linear(8, 2)

        m = FakeXLM()
        trainable, total = retrain._freeze_backbone_unfreeze_head(m)
        self.assertEqual(trainable, sum(p.numel() for p in m.classifier.parameters()))
        self.assertEqual(total, sum(p.numel() for p in m.parameters()))
        self.assertFalse(any(p.requires_grad for p in m.roberta.parameters()))
        self.assertTrue(all(p.requires_grad for p in m.classifier.parameters()))

    def test_auto_target_dispatches_to_both_models_on_mixed_feedback(self):
        entries = [
            {"id": i, "content_text": f"English factual report number {i}", "feedback_type": "agree", "original_verdict": "REAL"}
            for i in range(4)
        ] + [
            {"id": 10 + i, "content_text": f"English hoax claim number {i}", "feedback_type": "agree", "original_verdict": "FAKE"}
            for i in range(4)
        ] + [
            {"id": 20, "content_text": "भारत सरकार की आधिकारिक रिपोर्ट जारी हुई।", "feedback_type": "agree", "original_verdict": "REAL"},
            {"id": 21, "content_text": "चौंकाने वाला वायरल दावा पूरी तरह फर्जी है!", "feedback_type": "agree", "original_verdict": "FAKE"},
        ]

        called_roles = []

        def fake_single(batch, model_dir, temperature_path, role, include_multilingual_anchors):
            called_roles.append((role, model_dir, include_multilingual_anchors, len(batch)))
            return {
                "status": "success",
                "role": role,
                "old_accuracy": 0.80,
                "new_accuracy": 0.90,
                "train_samples": len(batch) - 2,
                "val_samples": 2,
            }

        with (
            patch("ml_engine._has_model_weights", return_value=True),
            patch("ml_engine.reload_models", return_value=True) as mock_reload,
            patch("cache.clear_all", return_value=0) as mock_clear,
            patch.object(retrain, "_retrain_single_model", side_effect=fake_single),
        ):
            res = retrain.run_retrain(entries, target="auto")

        self.assertEqual(res["status"], "success")
        self.assertEqual(res["models_retrained"], ["primary", "multilingual"])
        self.assertEqual([r[0] for r in called_roles], ["primary", "multilingual"])
        # Primary receives English-only batch (8); multilingual receives combined batch (10) with multilingual anchors
        self.assertEqual(called_roles[0][3], 8)
        self.assertFalse(called_roles[0][2])
        self.assertEqual(called_roles[1][3], 10)
        self.assertTrue(called_roles[1][2])
        mock_reload.assert_called_once()
        mock_clear.assert_called_once()

    def test_auto_target_keeps_success_if_one_model_passes_and_other_rejects(self):
        entries = [
            {"id": i, "content_text": f"English report {i}", "feedback_type": "agree", "original_verdict": "REAL"}
            for i in range(3)
        ] + [
            {"id": 10 + i, "content_text": f"English fake {i}", "feedback_type": "agree", "original_verdict": "FAKE"}
            for i in range(3)
        ] + [
            {"id": 20, "content_text": "यह हिंदी खबर असली है।", "feedback_type": "agree", "original_verdict": "REAL"},
            {"id": 21, "content_text": "यह वायरल वीडियो पूरी तरह फर्जी है।", "feedback_type": "agree", "original_verdict": "FAKE"},
        ]

        def fake_single(batch, model_dir, temperature_path, role, include_multilingual_anchors):
            if role == "primary":
                return {"status": "rejected", "role": role, "reason": "Anchor gate failed", "old_accuracy": 0.9, "new_accuracy": 0.85}
            return {"status": "success", "role": role, "old_accuracy": 0.85, "new_accuracy": 0.95, "train_samples": 6, "val_samples": 2}

        with (
            patch("ml_engine._has_model_weights", return_value=True),
            patch("ml_engine.reload_models", return_value=True),
            patch("cache.clear_all", return_value=0),
            patch.object(retrain, "_retrain_single_model", side_effect=fake_single),
        ):
            res = retrain.run_retrain(entries, target="auto")

        self.assertEqual(res["status"], "success")
        self.assertEqual(res["models_retrained"], ["multilingual"])
        self.assertEqual(res["per_model_results"]["primary"]["status"], "rejected")
        self.assertEqual(res["per_model_results"]["multilingual"]["status"], "success")

    def test_swap_model_preserves_sidecar_metadata_files(self):
        """Swapping a model directory must retain existing sidecar JSONs copied into tmp_dir."""
        import json
        import shutil
        import tempfile

        tmp_root = tempfile.mkdtemp(prefix="fnds_swap_test_")
        try:
            target = os.path.join(tmp_root, "xlm_roberta_fakenews")
            backup_dir = os.path.join(tmp_root, "backup")
            os.makedirs(target, exist_ok=True)
            with open(os.path.join(target, "optimal_threshold.json"), "w", encoding="utf-8") as f:
                json.dump({"optimal_threshold": 0.51}, f)
            with open(os.path.join(target, "test_results.json"), "w", encoding="utf-8") as f:
                json.dump({"accuracy": 0.92}, f)

            mock_model = MagicMock()
            mock_model.save_pretrained.side_effect = lambda d, **kw: open(os.path.join(d, "model.safetensors"), "wb").write(b"new")
            mock_tok = MagicMock()
            mock_tok.save_pretrained.side_effect = lambda d: open(os.path.join(d, "tokenizer.json"), "w").write("{}")

            temp_path = os.path.join(target, "temperature.json")
            with patch.object(retrain, "BACKUP_DIR", backup_dir):
                retrain._swap_model(
                    mock_model,
                    mock_tok,
                    model_dir=target,
                    temperature_path=temp_path,
                    new_temperature=1.25,
                    dataset_size=12,
                )

            self.assertTrue(os.path.exists(os.path.join(target, "model.safetensors")))
            self.assertTrue(os.path.exists(os.path.join(target, "optimal_threshold.json")))
            self.assertTrue(os.path.exists(os.path.join(target, "test_results.json")))
            self.assertTrue(os.path.exists(temp_path))
            self.assertAlmostEqual(json.loads(open(temp_path).read())["temperature"], 1.25, places=3)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_training_pipeline_group_split_and_water_filling_cap(self):
        """Verify prepare_dataset_v4 group split has 0 leakage and train_classifier_v3 cap uses full budget."""
        import sys
        import pytest
        pd = pytest.importorskip("pandas")
        pytest.importorskip("sklearn")
        pytest.importorskip("datasets")

        scripts_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "training_scripts_backup")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import prepare_dataset_v4 as prep
        import train_classifier_v3 as trainer_mod

        rows = []
        for i in range(40):
            lbl = i % 2
            dg = prep._make_doc_group(f"Unique article headline number {i}")
            rows.append({"text": f"Headline {i}", "label": lbl, "source": "welfake_headline", "lang": "en", "doc_group": dg})
            rows.append({"text": f"Full article body {i}", "label": lbl, "source": "welfake_article", "lang": "en", "doc_group": dg})
        df = pd.DataFrame(rows)
        tr, va = prep._group_stratified_split(df, group_col="doc_group", n_splits=5, seed=42)
        self.assertEqual(len(set(tr["doc_group"]) & set(va["doc_group"])), 0)

        # Water-filling cap: 1 tiny source (4 rows) + 1 large source (100 rows), max_rows=60 -> must return 60 (not 34)
        cap_rows = []
        for i in range(2):
            cap_rows.append({"text": f"s0 {i}", "label": 0, "source": "tiny"})
            cap_rows.append({"text": f"s1 {i}", "label": 1, "source": "tiny"})
        for i in range(50):
            cap_rows.append({"text": f"l0 {i}", "label": 0, "source": "large"})
            cap_rows.append({"text": f"l1 {i}", "label": 1, "source": "large"})
        capped = trainer_mod._stratified_cap(pd.DataFrame(cap_rows), max_rows=60, seed=42)
        self.assertEqual(len(capped), 60)
        self.assertEqual(int((capped["label"] == 0).sum()), 30)
        self.assertEqual(int((capped["label"] == 1).sum()), 30)

    def test_stratified_split_preserves_sole_minority_class_in_train(self):
        train_idx, val_idx = retrain._stratified_train_val_indices([0, 0, 0, 0, 1], val_ratio=0.25)
        self.assertIn(4, train_idx)
        self.assertNotIn(4, val_idx)
        self.assertGreaterEqual(len(val_idx), 1)

    def test_swap_model_rolls_back_on_temperature_save_failure(self):
        import shutil
        import tempfile

        tmp_root = tempfile.mkdtemp(prefix="fnds_swap_rollback_")
        try:
            target = os.path.join(tmp_root, "roberta_primary")
            backup_dir = os.path.join(tmp_root, "backup")
            os.makedirs(target)
            with open(os.path.join(target, "model.safetensors"), "wb") as f:
                f.write(b"original-weights")

            mock_model = MagicMock()
            mock_model.save_pretrained.side_effect = lambda d, **kw: open(
                os.path.join(d, "model.safetensors"), "wb"
            ).write(b"new-weights")
            mock_tok = MagicMock()
            mock_tok.save_pretrained.side_effect = lambda d: open(
                os.path.join(d, "tokenizer.json"), "w"
            ).write("{}")

            with patch.object(retrain, "BACKUP_DIR", backup_dir), patch.object(
                retrain, "_save_temperature", side_effect=OSError("disk full")
            ):
                with self.assertRaises(OSError):
                    retrain._swap_model(
                        mock_model,
                        mock_tok,
                        model_dir=target,
                        temperature_path=os.path.join(target, "temperature.json"),
                        new_temperature=1.3,
                        dataset_size=10,
                    )

            with open(os.path.join(target, "model.safetensors"), "rb") as f:
                self.assertEqual(f.read(), b"original-weights")
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
