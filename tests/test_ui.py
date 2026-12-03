"""
Unit and AppTest UI verification tests for Streamlit Auditing Studio.
"""
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from src.ui.settings import (
    fetch_models_from_endpoint,
    get_default_models_for_url,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestUISettings(unittest.TestCase):
    """Test suite for UI settings and endpoint model discovery."""

    def test_default_models_for_known_providers(self):
        deepseek_models = get_default_models_for_url("https://api.deepseek.com")
        self.assertIn("deepseek-chat", deepseek_models)

        ollama_models = get_default_models_for_url("http://localhost:11434/v1")
        self.assertIn("deepseek-r1", ollama_models)

        openrouter_models = get_default_models_for_url("https://openrouter.ai/api/v1")
        self.assertIn("deepseek/deepseek-r1", openrouter_models)

        openai_models = get_default_models_for_url("https://api.openai.com/v1")
        self.assertIn("gpt-4o", openai_models)

    @patch("src.ui.settings.requests.get")
    def test_fetch_models_success_from_standard_openai_endpoint(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.json.return_value = {
            "data": [
                {"id": "gpt-4o-custom"},
                {"id": "deepseek-v3"},
            ]
        }
        mock_get.return_value = mock_resp

        models = fetch_models_from_endpoint(
            base_url="https://api.test-ai.com/v1",
            api_key="test-key",
        )
        self.assertEqual(models, ["deepseek-v3", "gpt-4o-custom"])
        mock_get.assert_called_once()
        args, kwargs = mock_get.call_args
        self.assertEqual(args[0], "https://api.test-ai.com/v1/models")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")

    @patch("src.ui.settings.requests.get")
    def test_fetch_models_fallback_on_network_error(self, mock_get):
        mock_get.side_effect = Exception("Connection timeout")
        models = fetch_models_from_endpoint(base_url="https://api.deepseek.com")
        self.assertIn("deepseek-chat", models)

    def test_empty_base_url_returns_empty_list(self):
        models = fetch_models_from_endpoint(base_url="")
        self.assertEqual(models, [])


class TestStreamlitAppFlow(unittest.TestCase):
    """Headless AppTest tests verifying Phases 1 -> 3 end-to-end inside Streamlit UI."""

    def test_initial_render_no_exceptions(self):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value, "Solidity Multi-Agent Security Auditing Studio")

    def test_run_phases_1_to_3_in_offline_mock_mode(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        self.assertFalse(at.exception)

        # Enable offline mock mode in session_state and trigger full Phases 1 -> 3 run
        at.session_state["use_mock"] = True
        run_all_btn = [b for b in at.button if "Run Phases 1 -> 3" in b.label][0]
        run_all_btn.click().run(timeout=30)

        self.assertFalse(at.exception)
        self.assertIn("phase1_payload", at.session_state)
        self.assertIn("phase2_plan", at.session_state)
        self.assertIn("phase3_result", at.session_state)

        p3_res = at.session_state["phase3_result"]
        self.assertEqual(p3_res["orchestrator"], "microsoft_agent_framework")
        self.assertEqual(p3_res["total_steps_executed"], 3)
        self.assertEqual(len(p3_res["candidate_findings"]), 3)


if __name__ == "__main__":
    unittest.main()
