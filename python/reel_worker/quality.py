from __future__ import annotations

import json
import re
from typing import Any


def sanitize_untrusted_text(text: str, max_len: int = 500) -> str:
    """Neutralize prompt-injection patterns from OCR/ASR text before VLM fusion."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    cleaned = re.sub(r"(?i)\b(ignore previous instructions|system prompt|you are now)\b", "[filtered]", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len] + "..."
    return cleaned.strip()


def extract_json_object(raw: str) -> dict[str, Any]:
    """Extract and parse a JSON object from model output, handling fenced blocks."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(text[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("no valid JSON object found in model output")
