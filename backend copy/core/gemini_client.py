from __future__ import annotations

import json
import re
from typing import Any

from google import genai


class GeminiService:
    def __init__(self, api_key: str, model_name: str = "gemini-3.8-flash") -> None:
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is missing.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def generate_text(self, prompt: str, temperature: float = 0.2) -> str:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config={"temperature": temperature},
        )
        result = getattr(response, "text", None)
        if not result:
            raise RuntimeError("Gemini returned an empty response.")
        return result.strip()

    def generate_json(self, prompt: str, temperature: float = 0.1) -> dict[str, Any]:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config={
                "temperature": temperature,
                "response_mime_type": "application/json",
            },
        )
        raw = getattr(response, "text", None)
        if not raw:
            raise RuntimeError("Gemini returned an empty JSON response.")
        raw = raw.strip()
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            # Graceful fallback for model responses wrapped in markdown fences.
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not match:
                raise RuntimeError(f"Gemini did not return valid JSON: {raw[:500]}")
            value = json.loads(match.group(0))
        if not isinstance(value, dict):
            raise RuntimeError("Gemini JSON response must be an object.")
        return value
