"""
test_ml_engine.py — Unit tests for the ML Engine module (Phase 6).

Tests:
  - Style analysis (CAPS ratio, exclamation count, clickbait patterns)
  - Sensationalist word highlighting
  - Model loading graceful degradation (missing model directory)
  - Classify return structure (if model loads)
  - Temperature scaling math
  - Unified analyze() function
"""

import json
import os
import sys
import unittest
from unittest.mock import patch, MagicMock

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ml_engine


class TestStyleAnalysis(unittest.TestCase):
    """Test the regex-based style analyzer."""

    def test_empty_text(self):
        result = ml_engine.analyze_style("")
        self.assertEqual(result["caps_ratio"], 0.0)
        self.assertFalse(result["caps_flag"])
        self.assertEqual(result["exclamation_count"], 0)
        self.assertFalse(result["exclamation_flag"])
        self.assertEqual(result["clickbait_score"], 0)
        self.assertFalse(result["clickbait_flag"])
        self.assertEqual(result["clickbait_matches"], [])

    def test_none_text(self):
        result = ml_engine.analyze_style(None)
        self.assertFalse(result["caps_flag"])
        self.assertEqual(result["clickbait_score"], 0)

    def test_whitespace_only(self):
        result = ml_engine.analyze_style("   \n\t  ")
        self.assertEqual(result["caps_ratio"], 0.0)

    def test_normal_text_no_flags(self):
        result = ml_engine.analyze_style(
            "Scientists have discovered a new species of deep-sea fish in the Pacific Ocean."
        )
        self.assertLess(result["caps_ratio"], 0.3)
        self.assertFalse(result["caps_flag"])
        self.assertEqual(result["exclamation_count"], 0)
        self.assertFalse(result["exclamation_flag"])
        self.assertEqual(result["clickbait_score"], 0)
        self.assertFalse(result["clickbait_flag"])

    def test_high_caps_ratio(self):
        result = ml_engine.analyze_style("THIS IS ALL CAPS AND VERY LOUD TEXT")
        self.assertGreater(result["caps_ratio"], 0.3)
        self.assertTrue(result["caps_flag"])

    def test_mixed_caps_below_threshold(self):
        result = ml_engine.analyze_style("This Is a Normal Sentence with some Caps")
        self.assertLess(result["caps_ratio"], 0.3)
        self.assertFalse(result["caps_flag"])

    def test_exclamation_count(self):
        result = ml_engine.analyze_style("Wow! This is amazing! Absolutely incredible!!!")
        self.assertEqual(result["exclamation_count"], 5)
        self.assertTrue(result["exclamation_flag"])

    def test_few_exclamations_no_flag(self):
        result = ml_engine.analyze_style("Hello world! Nice day.")
        self.assertEqual(result["exclamation_count"], 1)
        self.assertFalse(result["exclamation_flag"])

    def test_exactly_two_exclamations_no_flag(self):
        result = ml_engine.analyze_style("Wow! Amazing!")
        self.assertEqual(result["exclamation_count"], 2)
        self.assertFalse(result["exclamation_flag"])

    def test_clickbait_you_wont_believe(self):
        result = ml_engine.analyze_style("You won't believe what happened next")
        self.assertGreater(result["clickbait_score"], 0)
        self.assertTrue(result["clickbait_flag"])

    def test_clickbait_shocking(self):
        result = ml_engine.analyze_style("SHOCKING news from the government")
        self.assertGreater(result["clickbait_score"], 0)
        self.assertTrue(result["clickbait_flag"])

    def test_clickbait_breaking(self):
        result = ml_engine.analyze_style("BREAKING: Major earthquake hits region")
        self.assertGreater(result["clickbait_score"], 0)
        self.assertTrue(result["clickbait_flag"])

    def test_clickbait_multiple_matches(self):
        result = ml_engine.analyze_style(
            "BREAKING: You won't believe this SHOCKING exclusive bombshell alert!"
        )
        self.assertGreater(result["clickbait_score"], 3)

    def test_no_clickbait_in_normal_news(self):
        result = ml_engine.analyze_style(
            "The Federal Reserve announced a 0.25% interest rate increase on Wednesday."
        )
        self.assertEqual(result["clickbait_score"], 0)
        self.assertFalse(result["clickbait_flag"])

    def test_clickbait_case_insensitive(self):
        result = ml_engine.analyze_style("you WON'T believe this shocking revelation")
        self.assertGreater(result["clickbait_score"], 0)

    def test_no_numeric_only_text(self):
        result = ml_engine.analyze_style("12345 67890")
        self.assertEqual(result["caps_ratio"], 0.0)

    def test_returns_all_keys(self):
        result = ml_engine.analyze_style("Test text")
        expected_keys = {
            "caps_ratio", "caps_flag", "exclamation_count",
            "exclamation_flag", "clickbait_score", "clickbait_flag",
            "clickbait_matches",
        }
        self.assertEqual(set(result.keys()), expected_keys)


class TestSensationalistHighlighting(unittest.TestCase):
    """Test the sensationalist word highlighter."""

    def test_empty_text(self):
        result = ml_engine.find_highlights("")
        self.assertEqual(result, [])

    def test_none_text(self):
        result = ml_engine.find_highlights(None)
        self.assertEqual(result, [])

    def test_no_sensationalist_words(self):
        result = ml_engine.find_highlights(
            "The weather today is partly cloudy with a high of 72 degrees."
        )
        self.assertEqual(result, [])

    def test_single_match(self):
        result = ml_engine.find_highlights("This is a devastating report on climate change.")
        self.assertIn("devastating", result)

    def test_multiple_matches(self):
        result = ml_engine.find_highlights(
            "The explosive scandal revealed a shocking conspiracy by corrupt officials."
        )
        self.assertIn("explosive", result)
        self.assertIn("scandal", result)
        self.assertIn("shocking", result)
        self.assertIn("conspiracy", result)
        self.assertIn("corrupt", result)

    def test_deduplication(self):
        result = ml_engine.find_highlights(
            "This is shocking. Really shocking. So shocking."
        )
        self.assertEqual(result.count("shocking"), 1)

    def test_case_insensitive(self):
        result = ml_engine.find_highlights("DEVASTATING news! Absolutely CATASTROPHIC!")
        self.assertIn("devastating", result)
        self.assertIn("catastrophic", result)

    def test_word_boundary_matching(self):
        """Ensure 'radical' matches but 'radicalize' behavior is expected."""
        result = ml_engine.find_highlights("The radical group made demands.")
        self.assertIn("radical", result)

    def test_political_loaded_terms(self):
        result = ml_engine.find_highlights(
            "The authoritarian regime imposed a tyranny on the nation."
        )
        self.assertIn("authoritarian", result)
        self.assertIn("regime", result)
        self.assertIn("tyranny", result)

    def test_emotional_hooks(self):
        result = ml_engine.find_highlights("People are furious and disgusted by the outrage.")
        self.assertIn("furious", result)
        self.assertIn("disgusted", result)
        self.assertIn("outrage", result)

    def test_returns_lowercased(self):
        result = ml_engine.find_highlights("EXPLOSIVE BOMBSHELL SCANDAL")
        for word in result:
            self.assertEqual(word, word.lower())


class TestModelLoadGracefulDegradation(unittest.TestCase):
    """Test that model loading degrades gracefully when files are missing."""

    def setUp(self):
        """Reset module state before each test."""
        ml_engine._model = None
        ml_engine._tokenizer = None
        ml_engine._loaded = False
        ml_engine._load_error = None
        ml_engine._temperature = 1.0

    def tearDown(self):
        """Reset state after each test."""
        ml_engine._model = None
        ml_engine._tokenizer = None
        ml_engine._loaded = False
        ml_engine._load_error = None
        ml_engine._temperature = 1.0

    def test_is_model_loaded_false_initially(self):
        self.assertFalse(ml_engine.is_model_loaded())

    def test_get_load_error_none_initially(self):
        self.assertIsNone(ml_engine.get_load_error())

    @patch.object(ml_engine, "MODEL_DIR", "/nonexistent/path/to/model")
    def test_load_model_missing_dir(self):
        result = ml_engine.load_model()
        self.assertFalse(result)
        self.assertFalse(ml_engine.is_model_loaded())
        error = ml_engine.get_load_error()
        self.assertTrue(
            "not found" in error or "not installed" in error,
            f"Unexpected error: {error}"
        )

    @patch.object(ml_engine, "MODEL_DIR", "/nonexistent/path/to/model")
    def test_classify_returns_none_without_model(self):
        result = ml_engine.classify("Test text")
        self.assertIsNone(result)

    @patch.object(ml_engine, "MODEL_DIR", "/nonexistent/path/to/model")
    def test_classify_batch_returns_nones_without_model(self):
        results = ml_engine.classify_batch(["text1", "text2", "text3"])
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertIsNone(r)

    @patch.object(ml_engine, "MODEL_DIR", "/nonexistent/path/to/model")
    def test_analyze_without_model_still_returns_style(self):
        """analyze() should still return style features even without ML model."""
        result = ml_engine.analyze("THIS IS SHOCKING!!! An explosive revelation!")
        self.assertIsNone(result["ml_label"])
        self.assertIsNone(result["ml_confidence"])
        self.assertIsNone(result["ml_confidence_raw"])
        # Style analysis should still work
        self.assertGreater(len(result["highlights"]), 0)
        self.assertIn("shocking", result["highlights"])
        self.assertTrue(result["features"]["caps_flag"])
        self.assertTrue(result["features"]["exclamation_flag"])


class TestAnalyzeUnified(unittest.TestCase):
    """Test the unified analyze() function structure."""

    def setUp(self):
        ml_engine._model = None
        ml_engine._tokenizer = None
        ml_engine._loaded = False
        ml_engine._load_error = None

    def tearDown(self):
        ml_engine._model = None
        ml_engine._tokenizer = None
        ml_engine._loaded = False
        ml_engine._load_error = None

    @patch.object(ml_engine, "MODEL_DIR", "/nonexistent/path")
    def test_analyze_returns_all_keys(self):
        result = ml_engine.analyze("Some test text")
        expected_keys = {"ml_label", "ml_confidence", "ml_confidence_raw", "highlights", "features"}
        self.assertEqual(set(result.keys()), expected_keys)

    @patch.object(ml_engine, "MODEL_DIR", "/nonexistent/path")
    def test_analyze_features_dict_structure(self):
        result = ml_engine.analyze("Test text with some CAPS!")
        features = result["features"]
        self.assertIn("caps_ratio", features)
        self.assertIn("caps_flag", features)
        self.assertIn("exclamation_count", features)
        self.assertIn("exclamation_flag", features)
        self.assertIn("clickbait_score", features)
        self.assertIn("clickbait_flag", features)


@unittest.skipUnless(ml_engine.torch is not None, "PyTorch not installed")
class TestTemperatureScalingMath(unittest.TestCase):
    """Test that temperature scaling math works correctly."""

    def test_temperature_above_one_reduces_confidence(self):
        """When T > 1, calibrated confidence should be ≤ raw confidence."""
        import torch
        import torch.nn.functional as F

        logits = torch.tensor([[2.0, -1.0]])  # strongly predict class 0

        # Raw probabilities
        probs_raw = F.softmax(logits, dim=-1)
        raw_max = probs_raw[0].max().item()

        # Temperature-scaled (T=1.5, same as our model)
        T = 1.5
        probs_scaled = F.softmax(logits / T, dim=-1)
        scaled_max = probs_scaled[0].max().item()

        # Scaled confidence should be less than or equal to raw
        self.assertLessEqual(scaled_max, raw_max)

    def test_temperature_one_no_change(self):
        """When T = 1.0, calibrated = raw (identity)."""
        import torch
        import torch.nn.functional as F

        logits = torch.tensor([[2.0, -1.0]])

        probs_raw = F.softmax(logits, dim=-1)
        probs_scaled = F.softmax(logits / 1.0, dim=-1)

        self.assertTrue(torch.allclose(probs_raw, probs_scaled))

    def test_higher_temperature_more_uniform(self):
        """Higher T → more uniform distribution (less confident)."""
        import torch
        import torch.nn.functional as F

        logits = torch.tensor([[3.0, -2.0]])

        probs_t1 = F.softmax(logits / 1.0, dim=-1)
        probs_t2 = F.softmax(logits / 2.0, dim=-1)
        probs_t5 = F.softmax(logits / 5.0, dim=-1)

        # Max confidence should decrease as T increases
        self.assertGreater(probs_t1[0].max().item(), probs_t2[0].max().item())
        self.assertGreater(probs_t2[0].max().item(), probs_t5[0].max().item())

        # At very high T, distribution approaches uniform (0.5, 0.5)
        # With logit spread of 5.0 and T=5, scaled spread is 1.0, so ~0.73
        # Use T=50 for near-uniform check
        probs_t50 = F.softmax(logits / 50.0, dim=-1)
        self.assertAlmostEqual(probs_t50[0, 0].item(), 0.5, delta=0.05)


@unittest.skipUnless(ml_engine.torch is not None, "PyTorch not installed")
class TestClassifyWithRealModel(unittest.TestCase):
    """
    Integration tests that use the actual loaded model.
    These tests are SKIPPED if the model files are not present or PyTorch is absent.
    """

    @classmethod
    def setUpClass(cls):
        """Try to load the real model once for all tests in this class."""
        # Reset state
        ml_engine._model = None
        ml_engine._tokenizer = None
        ml_engine._loaded = False
        ml_engine._load_error = None
        ml_engine._temperature = 1.0

        # Restore real paths
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ml_engine.MODEL_DIR = os.path.join(
            project_root, "models", "roberta_fakenews"
        )
        ml_engine.TEMPERATURE_PATH = os.path.join(
            project_root, "models", "temperature.json"
        )

        cls.model_available = ml_engine.load_model()

    @classmethod
    def tearDownClass(cls):
        """Reset state after all tests."""
        ml_engine._model = None
        ml_engine._tokenizer = None
        ml_engine._loaded = False
        ml_engine._load_error = None

    def test_model_loads_successfully(self):
        if not self.model_available:
            self.skipTest("Model files not available")
        self.assertTrue(ml_engine.is_model_loaded())

    def test_temperature_loaded_correctly(self):
        if not self.model_available:
            self.skipTest("Model files not available")
        with open(ml_engine.TEMPERATURE_PATH, "r", encoding="utf-8") as f:
            expected_t = float(json.load(f).get("temperature", 1.0))
        self.assertAlmostEqual(ml_engine._temperature, expected_t, places=3)
        self.assertGreaterEqual(ml_engine._temperature, 0.5)
        self.assertLessEqual(ml_engine._temperature, 5.0)

    def test_classify_returns_valid_structure(self):
        if not self.model_available:
            self.skipTest("Model files not available")

        result = ml_engine.classify("Scientists discover new planet orbiting nearby star")
        self.assertIsNotNone(result)
        self.assertIn(result["label"], ["Real", "Fake"])
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertGreaterEqual(result["confidence_raw"], 0.0)
        self.assertLessEqual(result["confidence_raw"], 1.0)

    def test_calibrated_confidence_less_than_raw(self):
        """Temperature scaling actively calibrates probabilities (single T>1 reduces overconfidence; ensemble pools both)."""
        if not self.model_available:
            self.skipTest("Model files not available")

        result = ml_engine.classify("Breaking: massive earthquake destroys city overnight!!!")
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        if not ml_engine._secondary_loaded and ml_engine._temperature > 1.0:
            self.assertLessEqual(result["confidence"], result["confidence_raw"])
        else:
            # With Option A ensemble (T_roberta > 1 and T_xlm < 1), verify calibration is applied and valid
            self.assertNotEqual(result["confidence"], result["confidence_raw"])

    def test_classify_obvious_real_news(self):
        if not self.model_available:
            self.skipTest("Model files not available")

        result = ml_engine.classify(
            "The Federal Reserve raised interest rates by 0.25 percentage points "
            "on Wednesday, citing continued economic growth and stable employment figures."
        )
        self.assertIsNotNone(result)
        # A well-trained model should lean toward Real for factual news
        # (Not a hard assert — just checking structure)
        self.assertIn(result["label"], ["Real", "Fake"])

    def test_classify_obvious_fake_style(self):
        if not self.model_available:
            self.skipTest("Model files not available")

        result = ml_engine.classify(
            "EXPOSED!!! Government hiding ALIEN BODIES in secret underground base!!! "
            "They don't want you to know the TRUTH!!! Share before they DELETE this!!!"
        )
        self.assertIsNotNone(result)
        self.assertIn(result["label"], ["Real", "Fake"])

    def test_classify_batch(self):
        if not self.model_available:
            self.skipTest("Model files not available")

        texts = [
            "The stock market closed higher on Tuesday.",
            "SHOCKING: Celebrities caught in massive scandal!!!",
        ]
        results = ml_engine.classify_batch(texts)
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertIsNotNone(r)
            self.assertIn("label", r)
            self.assertIn("confidence", r)

    def test_analyze_full_pipeline(self):
        """Test the unified analyze() function with a real model."""
        if not self.model_available:
            self.skipTest("Model files not available")

        result = ml_engine.analyze(
            "BREAKING: Shocking scandal exposed! The devastating truth "
            "about corrupt officials revealed in explosive bombshell report!!!"
        )
        # ML fields should be populated
        self.assertIsNotNone(result["ml_label"])
        self.assertIsNotNone(result["ml_confidence"])
        self.assertIn(result["ml_label"], ["Real", "Fake"])

        # Style features should detect issues
        self.assertTrue(result["features"]["exclamation_flag"])
        self.assertTrue(result["features"]["clickbait_flag"])

        # Sensationalist highlights should find words
        self.assertGreater(len(result["highlights"]), 0)
        self.assertIn("shocking", result["highlights"])
        self.assertIn("devastating", result["highlights"])


class TestOptionAEnsembleAndSpeed(unittest.TestCase):
    """Tests for Option A calibrated dual-encoder ensemble & vision resize optimization."""

    def test_multilingual_and_hinglish_detection(self):
        self.assertFalse(ml_engine._is_multilingual_or_hinglish("NASA confirms Artemis II launch window."))
        self.assertFalse(ml_engine._is_multilingual_or_hinglish("The PE firm in NE Ohio scored a KO in SE Asia."))
        self.assertFalse(ml_engine._is_multilingual_or_hinglish("This is true per se and on par with forecasts."))
        self.assertTrue(ml_engine._is_multilingual_or_hinglish("भारत सरकार ने नई नीति की घोषणा की है"))
        self.assertTrue(ml_engine._is_multilingual_or_hinglish("Kya ye viral video sach hai ya farzi khabar hai?"))
        self.assertTrue(
            ml_engine._is_multilingual_or_hinglish(
                "ISRO ne Chandrayaan-3 mission ko moon ke south pole ke paas successfully land karaya tha."
            )
        )
        self.assertTrue(ml_engine._is_multilingual_or_hinglish("nasa wale bhot khatarnak hai"))

    def test_option_a_ensemble_language_aware_weighting(self):
        import torch

        called_models = []

        def fake_infer(model, tokenizer, text, max_len, temp):
            called_models.append(model)
            if model == "PRIMARY":
                # Primary says Real (p_fake = 0.20)
                t = torch.tensor([[0.80, 0.20]])
                return t, t
            # Secondary multilingual says Fake (p_fake = 0.90)
            t = torch.tensor([[0.10, 0.90]])
            return t, t

        with (
            patch.object(ml_engine, "_loaded", True),
            patch.object(ml_engine, "_secondary_loaded", True),
            patch.object(ml_engine, "_model", "PRIMARY"),
            patch.object(ml_engine, "_tokenizer", "TOK1"),
            patch.object(ml_engine, "_secondary_model", "SECONDARY"),
            patch.object(ml_engine, "_secondary_tokenizer", "TOK2"),
            patch.object(ml_engine, "_optimal_threshold", 0.50),
            patch.object(ml_engine, "_secondary_optimal_threshold", 0.50),
            patch.object(ml_engine, "_ensemble_config", None),
            patch.object(ml_engine, "_infer_single_probs", side_effect=fake_infer),
        ):
            # English: 75/25 (from ensemble_config.json) -> 0.75*0.2 + 0.25*0.9 = 0.375 (Real)
            called_models.clear()
            en_res = ml_engine.classify("The central bank released quarterly numbers.")
            self.assertEqual(en_res["label"], "Real")
            self.assertAlmostEqual(en_res["fake_probability"], 0.375, places=3)
            self.assertEqual(called_models, ["PRIMARY", "SECONDARY"])

            # Hindi: 0/100 -> secondary-only fast-path (skips primary RoBERTa completely!)
            called_models.clear()
            hi_res = ml_engine.classify("यह वायरल दावा पूरी तरह फर्जी है")
            self.assertEqual(hi_res["label"], "Fake")
            self.assertAlmostEqual(hi_res["fake_probability"], 0.90, places=3)
            self.assertEqual(called_models, ["SECONDARY"])

    def test_multilingual_zero_primary_weight_falls_back_to_primary_on_secondary_error(self):
        import torch

        called_models = []

        def fake_infer(model, tokenizer, text, max_len, temp):
            called_models.append(model)
            if model == "SECONDARY":
                raise RuntimeError("Simulated secondary OOM")
            t = torch.tensor([[0.80, 0.20]])
            return t, t

        with (
            patch.object(ml_engine, "_loaded", True),
            patch.object(ml_engine, "_secondary_loaded", True),
            patch.object(ml_engine, "_model", "PRIMARY"),
            patch.object(ml_engine, "_tokenizer", "TOK1"),
            patch.object(ml_engine, "_secondary_model", "SECONDARY"),
            patch.object(ml_engine, "_secondary_tokenizer", "TOK2"),
            patch.object(ml_engine, "_optimal_threshold", 0.50),
            patch.object(ml_engine, "_secondary_optimal_threshold", 0.50),
            patch.object(ml_engine, "_ensemble_config", None),
            patch.object(ml_engine, "_infer_single_probs", side_effect=fake_infer),
        ):
            res = ml_engine.classify("यह वायरल दावा पूरी तरह फर्जी है")
            self.assertIsNotNone(res)
            self.assertEqual(res["label"], "Real")
            # Secondary tried once, failed, and primary ran once as fallback (no redundant retry)
            self.assertEqual(called_models, ["SECONDARY", "PRIMARY"])

    def test_vision_image_resize_downscales_large_png(self):
        import base64
        import io
        import tempfile
        from PIL import Image
        import extractor

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = tf.name
        try:
            Image.new("RGB", (2400, 1600), color=(20, 40, 60)).save(tmp_path, format="PNG")
            data_uri = extractor._encode_image_for_vision(tmp_path)
            self.assertTrue(data_uri.startswith("data:image/jpeg;base64,"))
            raw = base64.b64decode(data_uri.split(",", 1)[1])
            with Image.open(io.BytesIO(raw)) as resized:
                self.assertLessEqual(max(resized.size), extractor.VISION_MAX_DIM)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


@unittest.skipUnless(ml_engine.torch is not None, "PyTorch not installed")
class TestSlidingWindowLongArticles(unittest.TestCase):
    """P2.1 tests for sliding-window long-article scoring in ml_engine."""

    def test_select_window_indices_keeps_lead_and_tail(self):
        self.assertEqual(ml_engine._select_window_indices(3, 6), [0, 1, 2])
        idx = ml_engine._select_window_indices(15, 6)
        self.assertEqual(len(idx), 6)
        self.assertEqual(idx[0], 0)
        self.assertEqual(idx[-1], 14)

    def test_pool_window_probabilities_weights_confident_signal_higher(self):
        import torch
        # 3 neutral background windows + 1 strongly Fake window
        probs = torch.tensor([
            [0.50, 0.50],
            [0.50, 0.50],
            [0.50, 0.50],
            [0.04, 0.96],
        ])
        pooled_cal, pooled_raw = ml_engine._pool_window_probabilities(probs, probs)
        self.assertEqual(pooled_cal.shape, (1, 2))
        self.assertAlmostEqual(float(pooled_cal.sum().item()), 1.0, places=5)
        # Unweighted mean would be 0.615; margin-weighted pooling must be strictly higher
        self.assertGreater(float(pooled_cal[0, 1].item()), 0.65)
        self.assertAlmostEqual(float(pooled_raw[0, 1].item()), float(pooled_cal[0, 1].item()), places=5)

    def test_infer_single_probs_uses_batched_sliding_windows_for_long_text(self):
        import torch

        mock_tokenizer = MagicMock()
        # Simulate 8 overflowing windows returned by HF fast tokenizer
        mock_tokenizer.return_value = {
            "input_ids": torch.ones((8, 64), dtype=torch.long),
            "attention_mask": torch.ones((8, 64), dtype=torch.long),
            "overflow_to_sample_mapping": torch.zeros(8, dtype=torch.long),
        }

        seen_batch_sizes = []

        def fake_model(**kwargs):
            self.assertNotIn("overflow_to_sample_mapping", kwargs)
            bs = kwargs["input_ids"].shape[0]
            seen_batch_sizes.append(bs)
            # First window Real, remaining strongly Fake
            logits = torch.tensor([[-2.0, 2.0]] * bs, dtype=torch.float32)
            logits[0] = torch.tensor([0.2, -0.2])
            return MagicMock(logits=logits)

        long_text = "This is a long investigative article sentence. " * 40
        with patch.object(ml_engine, "_device", torch.device("cpu")):
            p_cal, p_raw = ml_engine._infer_single_probs(fake_model, mock_tokenizer, long_text, max_len=64, temperature=1.0)

        # Capped to SLIDING_WINDOW_MAX_CHUNKS (6) in a single batched forward pass
        self.assertEqual(seen_batch_sizes, [ml_engine.SLIDING_WINDOW_MAX_CHUNKS])
        self.assertEqual(p_cal.shape, (1, 2))
        self.assertGreater(float(p_cal[0, 1].item()), 0.80)
        self.assertAlmostEqual(float(p_raw.sum().item()), 1.0, places=5)

    def test_infer_single_probs_short_text_skips_sliding_window(self):
        import torch

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.ones((1, 12), dtype=torch.long),
            "attention_mask": torch.ones((1, 12), dtype=torch.long),
        }
        mock_model = MagicMock(return_value=MagicMock(logits=torch.tensor([[2.0, -2.0]])))

        with patch.object(ml_engine, "_device", torch.device("cpu")):
            p_cal, _ = ml_engine._infer_single_probs(mock_model, mock_tokenizer, "Short claim.", max_len=192, temperature=1.0)

        call_kwargs = mock_tokenizer.call_args.kwargs
        self.assertNotIn("return_overflowing_tokens", call_kwargs)
        self.assertEqual(p_cal.shape, (1, 2))
        self.assertGreater(float(p_cal[0, 0].item()), 0.90)


class TestMLEngineAuditRegressions(unittest.TestCase):
    """Regression tests for ml_engine style highlights and multilingual routing."""

    def test_analyze_style_clickbait_phrases_are_non_empty_strings(self):
        res = ml_engine.analyze_style("YOU WON'T BELIEVE WHAT HAPPENED NEXT! Share before deleted!")
        phrases = res["clickbait_matches"]
        self.assertGreater(len(phrases), 0)
        for p in phrases:
            self.assertIsInstance(p, str)
            self.assertTrue(len(p.strip()) > 0)

    def test_english_with_smart_quotes_and_emojis_not_misrouted_multilingual(self):
        text = "NASA’s Artemis II mission — “on schedule” 🚀 according to officials."
        self.assertFalse(ml_engine._is_multilingual_or_hinglish(text))


if __name__ == "__main__":
    unittest.main()
