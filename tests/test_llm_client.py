"""
Unit tests for LLM Client Abstraction Layer (Task 2.2).
"""
import json
import unittest
from unittest.mock import MagicMock, patch
import requests

from src.common.llm_client import (
    BaseLLMClient,
    MockLLMClient,
    OpenAILikeClient,
    LLMClientError,
    LLMAPIError,
    LLMResponseParsingError,
)


class TestMockLLMClient(unittest.TestCase):
    """Test suite covering MockLLMClient behavior and contract."""

    def test_mock_returns_queued_dict_fifo(self):
        client = MockLLMClient(responses=[
            {"step": 1, "status": "ok"},
            {"step": 2, "status": "ok"},
        ])
        res1 = client.generate_json("sys", "user1")
        self.assertEqual(res1, {"step": 1, "status": "ok"})
        self.assertEqual(client.call_count, 1)

        res2 = client.generate_json("sys", "user2")
        self.assertEqual(res2, {"step": 2, "status": "ok"})
        self.assertEqual(client.call_count, 2)

    def test_mock_parses_json_string(self):
        client = MockLLMClient(responses=['{"result": "success"}'])
        res = client.generate_json("sys", "user")
        self.assertEqual(res, {"result": "success"})

    def test_mock_raises_on_malformed_json_string(self):
        client = MockLLMClient(responses=['{"bad_json: missing_brace'])
        with self.assertRaises(LLMResponseParsingError) as ctx:
            client.generate_json("sys", "user")
        self.assertEqual(ctx.exception.raw_content, '{"bad_json: missing_brace')

    def test_mock_uses_default_response_when_queue_empty(self):
        client = MockLLMClient(default_response={"default": True})
        res1 = client.generate_json("sys", "user1")
        res2 = client.generate_json("sys", "user2")
        self.assertEqual(res1, {"default": True})
        self.assertEqual(res2, {"default": True})

    def test_mock_raises_error_when_queue_exhausted_and_no_default(self):
        client = MockLLMClient()
        with self.assertRaises(LLMClientError):
            client.generate_json("sys", "user")

    def test_mock_raises_enqueued_exception(self):
        client = MockLLMClient(responses=[
            LLMAPIError("Simulated network timeout"),
            {"recovery": True},
        ])
        with self.assertRaises(LLMAPIError):
            client.generate_json("sys", "user1")

        # Second call returns the next item in queue
        res2 = client.generate_json("sys", "user2")
        self.assertEqual(res2, {"recovery": True})

    def test_mock_records_call_history_and_temperature(self):
        client = MockLLMClient(default_response={"ok": True})
        client.generate_json("sys_prompt", "user_prompt", temperature=0.2, custom_param=123)

        self.assertEqual(len(client.call_history), 1)
        record = client.call_history[0]
        self.assertEqual(record["system_prompt"], "sys_prompt")
        self.assertEqual(record["user_prompt"], "user_prompt")
        self.assertEqual(record["temperature"], 0.2)
        self.assertEqual(record["kwargs"], {"custom_param": 123})

    def test_mock_generate_text(self):
        client = MockLLMClient(responses=["Hello world", {"name": "Solidity"}])
        t1 = client.generate_text("sys", "u1")
        self.assertEqual(t1, "Hello world")
        t2 = client.generate_text("sys", "u2")
        self.assertEqual(json.loads(t2), {"name": "Solidity"})


class TestOpenAILikeClient(unittest.TestCase):
    """Test suite covering OpenAILikeClient with mocked HTTP transport."""

    def setUp(self):
        self.mock_session = MagicMock(spec=requests.Session)
        self.client = OpenAILikeClient(
            api_key="test-key-123",
            base_url="https://api.test-provider.com/v1",
            model="test-model",
            session=self.mock_session,
        )

    def test_successful_generate_json(self):
        mock_response = MagicMock(spec=requests.Response)
        mock_response.ok = True
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"status": "audited", "score": 95}'
                    }
                }
            ]
        }
        self.mock_session.post.return_value = mock_response

        result = self.client.generate_json("sys_inst", "user_code", temperature=0.2)
        self.assertEqual(result, {"status": "audited", "score": 95})

        # Verify POST payload sent to endpoint
        self.mock_session.post.assert_called_once()
        call_args, call_kwargs = self.mock_session.post.call_args
        self.assertEqual(call_args[0], "https://api.test-provider.com/v1/chat/completions")
        headers = call_kwargs["headers"]
        self.assertEqual(headers["Authorization"], "Bearer test-key-123")
        payload = call_kwargs["json"]
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(payload["temperature"], 0.2)
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["messages"], [
            {"role": "system", "content": "sys_inst"},
            {"role": "user", "content": "user_code"},
        ])

    def test_api_http_error_raises_llm_api_error(self):
        mock_response = MagicMock(spec=requests.Response)
        mock_response.ok = False
        mock_response.status_code = 401
        mock_response.text = "Unauthorized: Invalid API key"
        self.mock_session.post.return_value = mock_response

        with self.assertRaises(LLMAPIError) as ctx:
            self.client.generate_json("sys", "user")
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertIn("Unauthorized", ctx.exception.response_body)

    def test_network_exception_raises_llm_api_error(self):
        self.mock_session.post.side_effect = requests.ConnectionError("Connection refused")

        with self.assertRaises(LLMAPIError) as ctx:
            self.client.generate_json("sys", "user")
        self.assertIn("Connection refused", str(ctx.exception))

    def test_malformed_json_response_raises_parsing_error(self):
        mock_response = MagicMock(spec=requests.Response)
        mock_response.ok = True
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "Not valid JSON output string"
                    }
                }
            ]
        }
        self.mock_session.post.return_value = mock_response

        with self.assertRaises(LLMResponseParsingError) as ctx:
            self.client.generate_json("sys", "user")
        self.assertEqual(ctx.exception.raw_content, "Not valid JSON output string")


if __name__ == "__main__":
    unittest.main()
