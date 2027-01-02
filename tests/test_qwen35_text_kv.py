import unittest
from unittest.mock import Mock

from duplex_kit.config import MODEL_PRESETS, apply_model_preset, detect_active_model_preset, DuplexKitConfig
from duplex_kit.llm.kv_driver import Qwen35TextKV


class TextKVTests(unittest.TestCase):
    def test_vision_presets_preserve_text_audio(self):
        cfg = DuplexKitConfig(mock=True)
        for key in ("gemma4_12b_q4_vision", "gemma4_e4b_q4_vision"):
            apply_model_preset(cfg, key)
            self.assertTrue(cfg.llm.force_text_audio)
            self.assertTrue(cfg.llm.mmproj_path)
            self.assertEqual(detect_active_model_preset(cfg), key)
        before = cfg.llm.mmproj_path
        result = apply_model_preset(cfg, "gemma4_e4b_q4_audio_kv")
        self.assertEqual(cfg.llm.mmproj_path, before)
        self.assertFalse(cfg.llm.force_text_audio)
        self.assertTrue(result["model_changed"])
        self.assertEqual(detect_active_model_preset(cfg), "gemma4_e4b_q4_audio_kv")

    def test_switch_from_audio(self):
        cfg = DuplexKitConfig()
        cfg.mock = True
        self.assertNotIn("qwen35_9b_q4", {p["id"] for p in MODEL_PRESETS})
        apply_model_preset(cfg, "gemma4_e4b_q4_audio_kv")
        apply_model_preset(cfg, "gemma4_12b_q4")
        self.assertEqual(cfg.llm.mmproj_path, "")
        self.assertEqual(detect_active_model_preset(cfg), "gemma4_12b_q4")

    def test_correction_and_probe_preserve_other_sequence(self):
        native = Mock(spec=["decode_tokens", "seq_rm", "tokenize"])
        native.tokenize.side_effect = lambda s, **kw: list(s.encode())
        native.decode_tokens.side_effect = lambda tokens, pos, *_: pos + len(tokens)
        driver = Qwen35TextKV(native)
        driver.decode_tokens([1], 0, 0)
        driver.decode_tokens([2], 0, 1)
        driver.text_begin(0, 1, "")
        driver.text_sync(0, "ab", 1)
        driver.decode_tokens([9], 3, 0)
        driver.seq_rm(0, 3, -1)
        self.assertEqual(driver.text_sync(0, "ac", 3), (3, 1, 1))
        driver.seq_rm(0, 2, -1)
        native.decode_tokens.assert_called_with([1, 97], 0, 0, False)
        self.assertEqual(driver.decode_tokens([3], 1, 1), 2)
