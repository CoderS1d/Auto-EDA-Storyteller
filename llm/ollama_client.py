"""Ollama HTTP API client — wraps the /api/generate and /api/tags endpoints."""
from __future__ import annotations

import logging
from typing import Any

import requests

import config

logger = logging.getLogger(__name__)

_FALLBACK_MODELS = ["mistral", "llama2"]
_SETUP_INSTRUCTIONS = (
    "Ollama is not running or the requested model is not available.\n"
    "  1. Install Ollama: https://ollama.com/download\n"
    "  2. Start the server:  ollama serve\n"
    "  3. Pull a model:      ollama pull llama3\n"
    "Re-run once Ollama is ready."
)


class OllamaClient:
    """HTTP client for a local Ollama instance.

    Parameters
    ----------
    base_url:
        Root URL of the Ollama API (default from ``config.OLLAMA_BASE_URL``).
    model:
        Model name to use for generation (default from ``config.DEFAULT_MODEL``).
    timeout:
        Request timeout in seconds (applies to generation calls).
    """

    def __init__(
        self,
        base_url: str = config.OLLAMA_BASE_URL,
        model: str = config.DEFAULT_MODEL,
        timeout: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    # ------------------------------------------------------------------
    # Availability / discovery
    # ------------------------------------------------------------------

    def is_available(self) -> bool:
        """Return True if Ollama is reachable *and* ``self.model`` is pulled.

        Logs a detailed warning with setup instructions when unavailable.
        """
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if resp.status_code != 200:
                logger.warning(
                    "Ollama returned HTTP %d. %s", resp.status_code, _SETUP_INSTRUCTIONS
                )
                return False
            model_names = [m["name"] for m in resp.json().get("models", [])]
            # Accept both exact match and base-name match (e.g. "llama3" matches "llama3:latest")
            available = any(
                self.model == name or name.startswith(self.model + ":")
                for name in model_names
            )
            if not available:
                logger.warning(
                    "Model '%s' is not pulled. Available: %s.\n%s",
                    self.model, model_names, _SETUP_INSTRUCTIONS,
                )
            return available
        except requests.exceptions.ConnectionError:
            logger.warning("Cannot reach Ollama at %s.\n%s", self.base_url, _SETUP_INSTRUCTIONS)
            return False

    def list_models(self) -> list[str]:
        """Return model name strings available on the Ollama instance.

        Returns an empty list on any error rather than raising.
        """
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", [])]
        except Exception as exc:  # noqa: BLE001
            logger.debug("list_models() failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1500,
    ) -> str:
        """Generate a completion for *prompt*.

        Parameters
        ----------
        prompt:
            User / instruction text.
        system:
            Optional system prompt prepended before the user prompt.
        temperature:
            Sampling temperature (0 = deterministic, 1 = creative).
        max_tokens:
            Maximum number of tokens to generate.

        Returns
        -------
        str
            The generated text from ``response_json["response"]``.

        Raises
        ------
        ConnectionError
            When the HTTP request fails (Ollama not running / network error).
        requests.HTTPError
            When Ollama returns a non-2xx status code.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system is not None:
            payload["system"] = system

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
        except requests.exceptions.ConnectionError as exc:
            raise ConnectionError(
                f"Could not reach Ollama at {self.base_url}. "
                "Is Ollama running? Run: ollama serve"
            ) from exc

        response.raise_for_status()
        return response.json()["response"]

    def generate_with_fallback(
        self,
        prompt: str,
        system: str | None = None,
    ) -> tuple[str, str]:
        """Try ``self.model``, then fallback models, then a hardcoded template.

        Returns
        -------
        (response_text, model_used)
            *model_used* is the model name that succeeded, or ``"fallback_template"``
            when all network calls fail.
        """
        candidates = [self.model] + [
            m for m in _FALLBACK_MODELS if m != self.model
        ]
        last_exc: Exception | None = None

        for candidate in candidates:
            try:
                original_model = self.model
                self.model = candidate
                text = self.generate(prompt, system=system)
                self.model = original_model
                logger.info("generate_with_fallback: succeeded with model '%s'", candidate)
                return text, candidate
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "generate_with_fallback: model '%s' failed: %s", candidate, exc
                )
                last_exc = exc
                self.model = original_model  # restore

        logger.warning(
            "All Ollama models failed (last error: %s). Returning hardcoded template.",
            last_exc,
        )
        template = (
            "[Auto EDA Storyteller — Offline Mode]\n\n"
            "The AI narrative could not be generated because Ollama is unavailable.\n"
            "Please start Ollama (`ollama serve`) and pull a model (`ollama pull llama3`), "
            "then re-run the analysis for a full AI-generated story."
        )
        return template, "fallback_template"

    # ------------------------------------------------------------------
    # Backward-compatible alias
    # ------------------------------------------------------------------

    def health_check(self) -> bool:
        """Return True if the Ollama service is reachable (HTTP 200 on /api/tags).

        .. deprecated::
            Prefer :meth:`is_available` which also verifies the model is pulled.
        """
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return r.status_code == 200
        except requests.exceptions.ConnectionError:
            return False


# ------------------------------------------------------------------
# Module-level helper
# ------------------------------------------------------------------

def check_ollama_setup(base_url: str = config.OLLAMA_BASE_URL) -> dict[str, Any]:
    """Probe the local Ollama installation and return a status dict.

    Returns
    -------
    dict with keys:
        running (bool)          — True when /api/tags returns HTTP 200.
        models (list[str])      — Names of pulled models (empty if not running).
        recommended_model (str|None) — First found among llama3, mistral, llama2; else None.
        setup_instructions (str)— Human-readable guidance.
    """
    _preferred = ["llama3", "mistral", "llama2"]
    client = OllamaClient(base_url=base_url)
    running = client.health_check()

    if not running:
        return {
            "running": False,
            "models": [],
            "recommended_model": None,
            "setup_instructions": _SETUP_INSTRUCTIONS,
        }

    models = client.list_models()
    base_names = [
        name.split(":")[0] for name in models
    ]  # strip tags like ":latest"
    recommended: str | None = next(
        (m for m in _preferred if m in base_names), None
    )

    if recommended:
        instructions = f"Ollama is running. Ready to use model '{recommended}'."
    elif models:
        instructions = (
            f"Ollama is running but none of the preferred models ({_preferred}) "
            f"are pulled. Available: {models}. "
            f"Run: ollama pull llama3"
        )
    else:
        instructions = (
            "Ollama is running but no models are pulled. "
            "Run: ollama pull llama3"
        )

    return {
        "running": True,
        "models": models,
        "recommended_model": recommended,
        "setup_instructions": instructions,
    }
