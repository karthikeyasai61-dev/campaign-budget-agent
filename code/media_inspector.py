"""Cached image and video inspection for creative-aware campaign decisions."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any

from retry_utils import call_with_backoff

CREATIVE_KEYWORDS_RE = re.compile(
    r"\b(video|image|photo|picture|poster|opening|scene|shot|frame|timestamp|"
    r"segment|visual|audio|sound|watch|demo|hook)\b",
    re.IGNORECASE,
)


def needs_media_inspection(question: str, video_segment_metrics: list[dict[str, Any]]) -> bool:
    """Return True when the request involves creative/visual/video details."""
    if video_segment_metrics:
        return True
    return bool(CREATIVE_KEYWORDS_RE.search(question or ""))


class MediaInspector:
    """Inspects ad images and videos once per asset and caches results to disk."""

    def __init__(
        self,
        dataset_dir: str | Path,
        cache_path: str | Path,
        model_name: str | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.cache_path = Path(cache_path)
        self.model_name = (
            model_name
            or os.environ.get("GEMINI_MODEL")
            or os.environ.get("MODEL_NAME")
            or "gemini-3.5-flash"
        )
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.cache_path.exists():
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @staticmethod
    def _file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:16]

    def inspect_asset(
        self,
        client: Any,
        media_path: str,
        usage_totals: dict[str, int],
    ) -> dict[str, Any] | None:
        """Return cached or freshly generated inspection summary for media_path."""
        if not media_path:
            return None

        full_path = self.dataset_dir / media_path
        if not full_path.exists():
            return {"media_path": media_path, "error": "file_not_found"}

        file_hash = self._file_sha256(full_path)
        cache_key = f"{media_path}::{file_hash}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        from google.genai import types

        mime_type, _ = mimetypes.guess_type(str(full_path))
        mime_type = mime_type or "application/octet-stream"
        is_video = mime_type.startswith("video/")

        prompt = (
            "Inspect this ad creative asset concisely for marketing decision-making.\n"
            "Return a JSON object with:\n"
            "- summary: 1-2 sentences describing what is shown.\n"
            "- key_elements: list of notable visual elements, on-screen text, or offers.\n"
            "- timeline: (for video only, else []) list of {timestamp: 'MM:SS-MM:SS', detail: '...'}.\n"
            "- cta_or_hook: opening hook or call-to-action visible in the asset."
        )

        if is_video:
            uploaded = client.files.upload(file=str(full_path))
            while getattr(uploaded.state, "name", str(uploaded.state)) == "PROCESSING":
                time.sleep(1.5)
                uploaded = client.files.get(name=uploaded.name)
            contents: Any = [uploaded, prompt]
        else:
            part = types.Part.from_bytes(
                data=full_path.read_bytes(),
                mime_type=mime_type,
            )
            contents = [part, prompt]

        resp = call_with_backoff(
            lambda: client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
        )

        usage = getattr(resp, "usage_metadata", None)
        if usage is not None:
            usage_totals["calls"] += 1
            usage_totals["input_tokens"] += getattr(usage, "prompt_token_count", 0) or 0
            usage_totals["output_tokens"] += getattr(usage, "candidates_token_count", 0) or 0

        try:
            parsed = json.loads(resp.text)
        except Exception:
            parsed = {"summary": resp.text}

        result = {"media_path": media_path, "analysis": parsed}
        self._cache[cache_key] = result
        self._save_cache()
        return result
