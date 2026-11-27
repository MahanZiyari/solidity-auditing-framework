"""
Unit tests for Streamlit UI helpers, settings, and model discovery.
"""
import unittest
from unittest.mock import MagicMock, patch

from src.ui.settings import (
    PROVIDER_PRESETS,
    fetch_models_from_endpoint,
    get_default_models_for_url,
)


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

        # When endpoint fails, falls back to default provider list for deepseek
        models = fetch_models_from_endpoint(base_url="https://api.deepseek.com")
        self.assertIn("deepseek-chat", models)

    def test_empty_base_url_returns_empty_list(self):
        models = fetch_models_from_endpoint(base_url="")
        self.assertEqual(models, [])


if __name__ == "__main__":
    unittest.main()
