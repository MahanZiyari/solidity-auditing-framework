"""
LLM Client abstraction layer for the Solidity Auditing Framework.

Provides:
- BaseLLMClient: Abstract interface for LLM calls.
- MockLLMClient: Deterministic, offline mock client for unit and integration testing.
- OpenAILikeClient: Universal client supporting OpenAI-compatible endpoints
  (OpenAI, Azure, vLLM, Ollama, LiteLLM) with strict JSON enforcement.
"""
from __future__ import annotations

import abc
import json
import os
from typing import Any, Callable, Dict, List, Optional, Union
import requests


class LLMClientError(Exception):
    """Base exception for all LLM client errors."""
    pass


class LLMAPIError(LLMClientError):
    """Raised when an API call fails with an HTTP error or network failure."""

    def __init__(self, message: str, status_code: int | None = None, response_body: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


class LLMResponseParsingError(LLMClientError):
    """Raised when the LLM response cannot be decoded into JSON."""

    def __init__(self, message: str, raw_content: str):
        super().__init__(message)
        self.raw_content = raw_content


class BaseLLMClient(abc.ABC):
    """Abstract interface for LLM client communication."""

    @abc.abstractmethod
    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Generate a structured JSON response from system and user prompts.

        Args:
            system_prompt: System role instructions.
            user_prompt: User/Task prompt with static analysis payload.
            temperature: Sampling temperature (default 0.2).
            **kwargs: Extra model parameters.

        Returns:
            dict[str, Any]: Parsed JSON dictionary.

        Raises:
            LLMClientError: If network, API, or JSON parsing fails.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        **kwargs: Any,
    ) -> str:
        """
        Generate plain text response from system and user prompts.
        """
        raise NotImplementedError


class MockLLMClient(BaseLLMClient):
    """
    Deterministic offline mock client for unit testing and CI/CD.

    Allows queuing pre-defined responses, simulating errors, and inspecting
    recorded prompt history without sending network requests.
    """

    def __init__(
        self,
        responses: Optional[List[Union[dict[str, Any], str, Exception]]] = None,
        default_response: Optional[Union[dict[str, Any], str]] = None,
    ):
        """
        Args:
            responses: Sequence of canned responses (dict, string, or Exception) popped in FIFO order.
            default_response: Fallback response if queue is exhausted.
        """
        self._queue: List[Union[dict[str, Any], str, Exception]] = list(responses) if responses else []
        self._default_response = default_response
        self.call_history: List[Dict[str, Any]] = []

    def queue_response(self, response: Union[dict[str, Any], str, Exception]) -> None:
        """Enqueue an additional canned response or exception."""
        self._queue.append(response)

    def set_default_response(self, response: Union[dict[str, Any], str]) -> None:
        """Set fallback response when queue is empty."""
        self._default_response = response

    @property
    def call_count(self) -> int:
        return len(self.call_history)

    def _next_item(self) -> Union[dict[str, Any], str]:
        if self._queue:
            item = self._queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        if self._default_response is not None:
            return self._default_response
        raise LLMClientError("MockLLMClient response queue is empty and no default_response set.")

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.call_history.append({
            "mode": "json",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": temperature,
            "kwargs": kwargs,
        })
        item = self._next_item()
        if isinstance(item, dict):
            return item
        if isinstance(item, str):
            try:
                return json.loads(item)
            except json.JSONDecodeError as exc:
                raise LLMResponseParsingError(
                    f"Mock response string could not be parsed as JSON: {exc.msg}",
                    raw_content=item,
                ) from exc
        raise LLMClientError(f"Unexpected mock response type: {type(item).__name__}")

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        **kwargs: Any,
    ) -> str:
        self.call_history.append({
            "mode": "text",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "temperature": temperature,
            "kwargs": kwargs,
        })
        item = self._next_item()
        if isinstance(item, str):
            return item
        if isinstance(item, dict):
            return json.dumps(item)
        raise LLMClientError(f"Unexpected mock response type: {type(item).__name__}")


class OpenAILikeClient(BaseLLMClient):
    """
    Standard client for OpenAI-compatible completions endpoints.

    Supports OpenAI, Azure OpenAI, vLLM, LiteLLM, Ollama, and local sidecars.
    Guarantees enforcement of `response_format={"type": "json_object"}`.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0,
        session: Optional[requests.Session] = None,
    ):
        """
        Args:
            api_key: API authorization key (defaults to OPENAI_API_KEY env var).
            base_url: Base URL (defaults to OPENAI_BASE_URL or https://api.openai.com/v1).
            model: Target model identifier (defaults to OPENAI_MODEL or 'gpt-4o').
            timeout: Request timeout in seconds.
            session: Optional custom requests Session.
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (
            base_url
            or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        self.timeout = timeout
        self.session = session or requests.Session()

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        **kwargs: Any,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            **kwargs,
        }

        raw_text = self._post_chat_completion(payload)
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise LLMResponseParsingError(
                f"Failed to decode LLM response as JSON: {exc.msg}",
                raw_content=raw_text,
            ) from exc

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        **kwargs: Any,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            **kwargs,
        }
        return self._post_chat_completion(payload)

    def _post_chat_completion(self, payload: dict[str, Any]) -> str:
        endpoint = f"{self.base_url}/chat/completions"
        headers = self._build_headers()

        try:
            response = self.session.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise LLMAPIError(f"HTTP request to LLM endpoint failed: {str(exc)}") from exc

        if not response.ok:
            raise LLMAPIError(
                f"LLM API returned status {response.status_code}: {response.text}",
                status_code=response.status_code,
                response_body=response.text,
            )

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            return content
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise LLMAPIError(
                f"Unexpected response format from LLM API: {response.text}",
                status_code=response.status_code,
                response_body=response.text,
            ) from exc
