from __future__ import annotations

import os
from typing import Any, Optional

from reel_worker.quality import extract_json_object, sanitize_untrusted_text


class HostedVlmProvider:
    def __init__(self, endpoint: Optional[str], model: Optional[str]) -> None:
        self.endpoint = endpoint or os.environ.get("REEL_ENGINE_HOSTED_ENDPOINT")
        self.model = model or os.environ.get("REEL_ENGINE_HOSTED_MODEL")
        self.api_key = os.environ.get("REEL_ENGINE_HOSTED_API_KEY")
        if not self.endpoint or not self.model or not self.api_key:
            raise RuntimeError(
                "hosted profile requires endpoint, model, and REEL_ENGINE_HOSTED_API_KEY env var"
            )

    def reason(
        self,
        asr_lines: list[str],
        ocr_lines: list[str],
        duration_ms: int,
    ) -> dict[str, Any]:
        import httpx

        safe_asr = "\n".join(sanitize_untrusted_text(x) for x in asr_lines[:40])
        safe_ocr = "\n".join(sanitize_untrusted_text(x) for x in ocr_lines[:40])

        prompt = (
            "Extract grounded JSON (summary, topics, entities, key_takeaways, recommendations, uncertainties) "
            "from the following authorized evidence only. Never invent facts.\n"
            f"Duration ms: {duration_ms}\nASR:\n{safe_asr}\nOCR:\n{safe_ocr}\n"
        )

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(self.endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        return extract_json_object(content)
