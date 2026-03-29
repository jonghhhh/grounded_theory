"""
Grounded Theory Framework - LLM Client
Supports Google Gemini (primary) and OpenAI-compatible APIs.
"""
import json
import time
import os

from config import GTConfig


def create_client(config: GTConfig) -> "LLMClient":
    """Factory: return GeminiClient if api_base_url contains 'google', else OpenAIClient."""
    base = config.api_base_url.lower()
    if "generativelanguage.googleapis.com" in base or "gemini" in config.model.lower():
        return GeminiClient(config)
    return OpenAIClient(config)


class LLMClient:
    """Base class for LLM clients."""

    def __init__(self, config: GTConfig):
        self.config = config

    def call(
        self,
        system_prompt: str,
        user_message: str,
        json_mode: bool = True,
        max_retries: int = 3,
        max_tokens_override: int | None = None,
    ) -> dict | str | None:
        raise NotImplementedError

    @staticmethod
    def _parse_json_response(text: str) -> dict | None:
        """Extract the first balanced JSON object from text using brace matching."""
        depth = 0
        start = None
        for i, ch in enumerate(text):
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        continue
        return None


class GeminiClient(LLMClient):
    """Google Gemini API client using the google-genai SDK."""

    def __init__(self, config: GTConfig):
        super().__init__(config)
        try:
            from google import genai
        except ImportError:
            raise ImportError("Install google-genai: pip install google-genai")
        api_key = config.api_key or os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            raise ValueError("Gemini API key required (set GEMINI_API_KEY or api_key in config)")
        self.genai_client = genai.Client(api_key=api_key)
        self.model = config.model or "gemini-2.5-flash"

    def call(
        self,
        system_prompt: str,
        user_message: str,
        json_mode: bool = True,
        max_retries: int = 3,
        max_tokens_override: int | None = None,
    ) -> dict | str | None:
        max_tok = max_tokens_override or self.config.max_tokens
        config_dict = {
            "system_instruction": system_prompt,
            "temperature": self.config.temperature,
            "max_output_tokens": max_tok,
        }
        if json_mode:
            config_dict["response_mime_type"] = "application/json"

        for attempt in range(max_retries):
            try:
                response = self.genai_client.models.generate_content(
                    model=self.model,
                    contents=[{"role": "user", "parts": [{"text": user_message}]}],
                    config=config_dict,
                )
                text = response.text.strip()
                if not json_mode:
                    return text
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return self._parse_json_response(text)
            except Exception as e:
                err_str = str(e).lower()
                if "429" in err_str or "resource" in err_str or "quota" in err_str:
                    wait = 2 ** (attempt + 1)
                    print(f"  Rate limited. Waiting {wait}s...")
                    time.sleep(wait)
                elif "500" in err_str or "503" in err_str:
                    wait = 2 ** (attempt + 1)
                    print(f"  Server error. Waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  Gemini error: {e}")
                    return None
        print("  Max retries exceeded.")
        return None


class OpenAIClient(LLMClient):
    """OpenAI-compatible API client."""

    def __init__(self, config: GTConfig):
        super().__init__(config)
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Install the openai package: pip install openai")
        self.client = OpenAI(api_key=config.api_key, base_url=config.api_base_url)

    def call(
        self,
        system_prompt: str,
        user_message: str,
        json_mode: bool = True,
        max_retries: int = 3,
        max_tokens_override: int | None = None,
    ) -> dict | str | None:
        from openai import RateLimitError, APIError

        max_tok = max_tokens_override or self.config.max_tokens
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        kwargs = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": max_tok,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(**kwargs)
                text = response.choices[0].message.content.strip()
                if not json_mode:
                    return text
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return self._parse_json_response(text)
            except RateLimitError:
                wait = 2 ** (attempt + 1)
                print(f"  Rate limited. Waiting {wait}s...")
                time.sleep(wait)
            except APIError as e:
                if e.status_code and e.status_code >= 500:
                    wait = 2 ** (attempt + 1)
                    print(f"  Server error ({e.status_code}). Waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  API error: {e}")
                    return None
            except Exception as e:
                print(f"  Unexpected error: {e}")
                return None
        print("  Max retries exceeded.")
        return None
