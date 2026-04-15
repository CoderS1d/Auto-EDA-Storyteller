"""Unit tests for OllamaClient and check_ollama_setup."""
from __future__ import annotations

from unittest.mock import MagicMock, call, patch

import pytest
import requests

from llm.ollama_client import OllamaClient, check_ollama_setup


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _tags_response(model_names: list[str]) -> MagicMock:
    """Build a mock /api/tags response containing *model_names*."""
    mock = MagicMock(status_code=200)
    mock.json.return_value = {"models": [{"name": n} for n in model_names]}
    return mock


# ==================================================================
# Constructor / base_url normalisation
# ==================================================================

def test_trailing_slash_stripped() -> None:
    client = OllamaClient(base_url="http://localhost:11434/")
    assert not client.base_url.endswith("/")


def test_defaults_stored() -> None:
    client = OllamaClient(base_url="http://example.com", model="myllm", timeout=60)
    assert client.model == "myllm"
    assert client.timeout == 60


# ==================================================================
# is_available
# ==================================================================

def test_is_available_true_when_model_present() -> None:
    client = OllamaClient(model="llama3")
    with patch("llm.ollama_client.requests.get",
               return_value=_tags_response(["llama3:latest"])):
        assert client.is_available() is True


def test_is_available_true_exact_name_match() -> None:
    client = OllamaClient(model="mistral")
    with patch("llm.ollama_client.requests.get",
               return_value=_tags_response(["mistral"])):
        assert client.is_available() is True


def test_is_available_false_model_missing() -> None:
    client = OllamaClient(model="llama3")
    with patch("llm.ollama_client.requests.get",
               return_value=_tags_response(["mistral"])):
        assert client.is_available() is False


def test_is_available_false_on_connection_error() -> None:
    client = OllamaClient()
    with patch("llm.ollama_client.requests.get",
               side_effect=requests.exceptions.ConnectionError):
        assert client.is_available() is False


def test_is_available_false_on_non_200() -> None:
    client = OllamaClient()
    mock_resp = MagicMock(status_code=503)
    with patch("llm.ollama_client.requests.get", return_value=mock_resp):
        assert client.is_available() is False


# ==================================================================
# list_models
# ==================================================================

def test_list_models_returns_names() -> None:
    client = OllamaClient()
    with patch("llm.ollama_client.requests.get",
               return_value=_tags_response(["llama3", "mistral"])):
        assert client.list_models() == ["llama3", "mistral"]


def test_list_models_empty_when_no_models() -> None:
    client = OllamaClient()
    mock = MagicMock(status_code=200)
    mock.json.return_value = {"models": []}
    with patch("llm.ollama_client.requests.get", return_value=mock):
        assert client.list_models() == []


def test_list_models_returns_empty_on_error() -> None:
    client = OllamaClient()
    with patch("llm.ollama_client.requests.get",
               side_effect=requests.exceptions.ConnectionError):
        assert client.list_models() == []


# ==================================================================
# generate
# ==================================================================

def test_generate_returns_response_text() -> None:
    client = OllamaClient()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": "Hello, world!"}
    with patch("llm.ollama_client.requests.post", return_value=mock_resp):
        assert client.generate("Test prompt") == "Hello, world!"


def test_generate_payload_includes_options() -> None:
    client = OllamaClient(base_url="http://localhost:11434", model="llama3")
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": "ok"}
    with patch("llm.ollama_client.requests.post", return_value=mock_resp) as mock_post:
        client.generate("ping", temperature=0.3, max_tokens=500)
    _, kwargs = mock_post.call_args
    payload = kwargs["json"]
    assert payload["model"] == "llama3"
    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0.3
    assert payload["options"]["num_predict"] == 500


def test_generate_includes_system_when_provided() -> None:
    client = OllamaClient()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": "ok"}
    with patch("llm.ollama_client.requests.post", return_value=mock_resp) as mock_post:
        client.generate("prompt", system="You are helpful.")
    payload = mock_post.call_args[1]["json"]
    assert payload["system"] == "You are helpful."


def test_generate_omits_system_when_none() -> None:
    client = OllamaClient()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": "ok"}
    with patch("llm.ollama_client.requests.post", return_value=mock_resp) as mock_post:
        client.generate("prompt")
    payload = mock_post.call_args[1]["json"]
    assert "system" not in payload


def test_generate_raises_connection_error_when_ollama_down() -> None:
    client = OllamaClient()
    with patch("llm.ollama_client.requests.post",
               side_effect=requests.exceptions.ConnectionError):
        with pytest.raises(ConnectionError) as exc_info:
            client.generate("hello")
    assert "ollama serve" in str(exc_info.value).lower()


def test_generate_raises_http_error_on_bad_status() -> None:
    client = OllamaClient()
    mock_resp = MagicMock()
    mock_resp.raise_for_status.side_effect = requests.HTTPError("404")
    with patch("llm.ollama_client.requests.post", return_value=mock_resp):
        with pytest.raises(requests.HTTPError):
            client.generate("fail")


def test_generate_uses_instance_timeout() -> None:
    client = OllamaClient(timeout=30)
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": "ok"}
    with patch("llm.ollama_client.requests.post", return_value=mock_resp) as mock_post:
        client.generate("ping")
    assert mock_post.call_args[1]["timeout"] == 30


# ==================================================================
# generate_with_fallback
# ==================================================================

def test_generate_with_fallback_returns_primary_model_on_success() -> None:
    client = OllamaClient(model="llama3")
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": "primary answer"}
    with patch("llm.ollama_client.requests.post", return_value=mock_resp):
        text, model_used = client.generate_with_fallback("q")
    assert text == "primary answer"
    assert model_used == "llama3"


def test_generate_with_fallback_tries_next_on_connection_error() -> None:
    client = OllamaClient(model="llama3")
    call_count = 0

    def _post_side_effect(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise requests.exceptions.ConnectionError("down")
        mock = MagicMock()
        mock.json.return_value = {"response": "fallback answer"}
        return mock

    with patch("llm.ollama_client.requests.post", side_effect=_post_side_effect):
        text, model_used = client.generate_with_fallback("q")

    assert text == "fallback answer"
    assert model_used in ("mistral", "llama2")


def test_generate_with_fallback_returns_template_when_all_fail() -> None:
    client = OllamaClient(model="llama3")
    with patch("llm.ollama_client.requests.post",
               side_effect=requests.exceptions.ConnectionError):
        text, model_used = client.generate_with_fallback("q")
    assert model_used == "fallback_template"
    assert "offline" in text.lower() or "unavailable" in text.lower()


def test_generate_with_fallback_passes_system_prompt() -> None:
    client = OllamaClient(model="llama3")
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"response": "ok"}
    with patch("llm.ollama_client.requests.post", return_value=mock_resp) as mock_post:
        client.generate_with_fallback("prompt", system="Be concise.")
    payload = mock_post.call_args[1]["json"]
    assert payload["system"] == "Be concise."


# ==================================================================
# health_check  (backward-compat alias)
# ==================================================================

def test_health_check_returns_true_on_200() -> None:
    client = OllamaClient()
    mock_resp = MagicMock(status_code=200)
    with patch("llm.ollama_client.requests.get", return_value=mock_resp):
        assert client.health_check() is True


def test_health_check_returns_false_on_connection_error() -> None:
    client = OllamaClient()
    with patch("llm.ollama_client.requests.get",
               side_effect=requests.exceptions.ConnectionError):
        assert client.health_check() is False


def test_health_check_returns_false_on_non_200() -> None:
    client = OllamaClient()
    mock_resp = MagicMock(status_code=500)
    with patch("llm.ollama_client.requests.get", return_value=mock_resp):
        assert client.health_check() is False


# ==================================================================
# check_ollama_setup
# ==================================================================

def test_check_ollama_setup_running_with_preferred_model() -> None:
    with patch("llm.ollama_client.requests.get",
               return_value=_tags_response(["llama3:latest", "mistral"])):
        result = check_ollama_setup()
    assert result["running"] is True
    assert "llama3" in result["models"] or any(
        "llama3" in m for m in result["models"]
    )
    assert result["recommended_model"] in ("llama3", "mistral")
    assert isinstance(result["setup_instructions"], str)


def test_check_ollama_setup_not_running() -> None:
    with patch("llm.ollama_client.requests.get",
               side_effect=requests.exceptions.ConnectionError):
        result = check_ollama_setup()
    assert result["running"] is False
    assert result["models"] == []
    assert result["recommended_model"] is None
    assert "ollama serve" in result["setup_instructions"].lower()


def test_check_ollama_setup_running_no_preferred_model() -> None:
    with patch("llm.ollama_client.requests.get",
               return_value=_tags_response(["codellama:latest"])):
        result = check_ollama_setup()
    assert result["running"] is True
    assert result["recommended_model"] is None
    assert "ollama pull" in result["setup_instructions"].lower()


def test_check_ollama_setup_running_no_models() -> None:
    mock = MagicMock(status_code=200)
    mock.json.return_value = {"models": []}
    with patch("llm.ollama_client.requests.get", return_value=mock):
        result = check_ollama_setup()
    assert result["running"] is True
    assert result["models"] == []
    assert result["recommended_model"] is None


def test_check_ollama_setup_returns_required_keys() -> None:
    with patch("llm.ollama_client.requests.get",
               side_effect=requests.exceptions.ConnectionError):
        result = check_ollama_setup()
    for k in ("running", "models", "recommended_model", "setup_instructions"):
        assert k in result, f"Missing key: {k}"


# ==================================================================
# Extended tests
# ==================================================================

def test_unavailable_client() -> None:
    """is_available() must return False and not propagate when the server is unreachable."""
    client = OllamaClient()
    with patch("llm.ollama_client.requests.get",
               side_effect=requests.exceptions.ConnectionError("connection refused")):
        result = client.is_available()
    assert result is False


def test_generate_raises_on_failure() -> None:
    """generate() must raise ConnectionError with 'ollama' in the message when the server is down."""
    client = OllamaClient()
    with patch("llm.ollama_client.requests.post",
               side_effect=requests.exceptions.ConnectionError("connection refused")):
        with pytest.raises(ConnectionError) as exc_info:
            client.generate("hello")
    assert "ollama" in str(exc_info.value).lower()
