"""One place that defines every LLM provider the app supports.

To add a provider: write a build function and add a Provider entry to PROVIDERS.
Each SDK is imported inside its build function, so the app still starts if one
provider's package is missing.
"""
import os
from dataclasses import dataclass
from typing import Callable, Optional

from langchain_core.language_models.chat_models import BaseChatModel


def _openai(model, temperature, max_tokens, api_key):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model, temperature=temperature, max_completion_tokens=max_tokens, api_key=api_key)


def _anthropic(model, temperature, max_tokens, api_key):
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=model, temperature=temperature, max_tokens=max_tokens, api_key=api_key)


def _gemini(model, temperature, max_tokens, api_key):
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model, temperature=temperature, max_output_tokens=max_tokens, google_api_key=api_key)


def _groq(model, temperature, max_tokens, api_key):
    from langchain_groq import ChatGroq
    return ChatGroq(model=model, temperature=temperature, max_tokens=max_tokens, api_key=api_key)


def _ollama(model, temperature, max_tokens, api_key):
    from langchain_ollama import ChatOllama
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return ChatOllama(model=model, temperature=temperature, num_predict=max_tokens, base_url=base_url)


@dataclass(frozen=True)
class Provider:
    name: str
    models: list
    build: Callable[..., BaseChatModel]
    env_keys: tuple = ()          # environment variables that may hold the API key; empty = no key needed
    max_temperature: float = 2.0  # Claude accepts 0-1, the others 0-2
    local: bool = False           # runs on your own machine (no data leaves it)

    @property
    def needs_key(self) -> bool:
        return bool(self.env_keys)


# Model lists are suggestions. You can type any other model name in the sidebar.
PROVIDERS = {
    "OpenAI": Provider("OpenAI", ["gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"], _openai, ("OPENAI_API_KEY",)),
    "Anthropic Claude": Provider("Anthropic Claude", ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"], _anthropic,
                                 ("ANTHROPIC_API_KEY",), max_temperature=1.0),
    "Google Gemini": Provider("Google Gemini", ["gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"], _gemini,
                              ("GOOGLE_API_KEY", "GEMINI_API_KEY")),
    "Groq": Provider("Groq", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"], _groq, ("GROQ_API_KEY",)),
    "Ollama (local)": Provider("Ollama (local)", ["gemma3:1b", "deepseek-v4.1-flash", "glm-5.3-flash", "glm5.3"], _ollama, local=True),
}


def ollama_is_running(timeout: float = 1.0) -> bool:
    """True if an Ollama server answers at OLLAMA_BASE_URL (it never does on a cloud host)."""
    import urllib.request
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def resolve_api_key(provider: Provider, typed_key: str = "") -> Optional[str]:
    """A key typed in the sidebar wins; otherwise use the first matching environment variable (.env)."""
    if typed_key.strip():
        return typed_key.strip()
    for name in provider.env_keys:
        if os.getenv(name):
            return os.getenv(name)
    return None


def friendly_error(provider: Provider, model: str, exc: Exception) -> str:
    """Turn a raw SDK exception into a message a user can act on."""
    text = str(exc)
    lowered = text.lower()
    if provider.local and ("connect" in lowered or "refused" in lowered):
        return "Could not reach Ollama. Start it with `ollama serve` and try again."
    if provider.local and "not found" in lowered:
        return f"Model `{model}` is not installed. Run `ollama pull {model}` and try again."
    if "401" in text or "invalid api key" in lowered or "authentication" in lowered or "api key not valid" in lowered:
        return f"{provider.name} rejected the API key. Check that it is correct and active."
    if "404" in text or "model_not_found" in lowered or "does not exist" in lowered:
        return f"{provider.name} does not recognise the model `{model}`. Pick another one or check the exact name."
    if "429" in text or "rate limit" in lowered or "quota" in lowered:
        return f"{provider.name} rate limit or quota reached. Wait a moment or check your plan."
    return f"{provider.name} returned an error: {type(exc).__name__}: {text[:300]}"
