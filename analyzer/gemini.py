from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import ValidationError

from analyzer.base import VideoAnalyzer
from models import AnalysisResult, AnalysisResultSchema

logger = logging.getLogger(__name__)

GEMINI_PROMPT = """Analyze this video clip and return a JSON object with these fields:
- summary: brief description of what happens (1 sentence, English)
- shot: "wide" | "medium" | "closeup" | "extreme_closeup" | "establishing" | "aerial" | "pov" | "detail"
  (aerial = drone top-down; pov = first-person/helmet cam; detail = macro/extreme closeup)
- movement: "static" | "pan" | "tilt" | "handheld" | "drone" | "gimbal" | "dolly" | "zoom"
- mood: "energetic" | "calm" | "dramatic" | "joyful" | "neutral" | "tense"
- vo_space: "room_for_vo" | "partial" | "no_room" | "ambient_only"
  (room_for_vo = silent or quiet ambient; partial = some speech but usable; no_room = loud dialogue unsuited; ambient_only = pure atmosphere)

Return ONLY valid JSON, no markdown, no explanation."""


class GeminiAnalyzer(VideoAnalyzer):
    name = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    async def _api_call(self, prompt: str, video_part: types.Part) -> str:
        for attempt in range(3):
            try:
                response = await asyncio.to_thread(
                    self.client.models.generate_content,
                    model=self.model,
                    contents=[video_part, prompt],
                )
                return "".join(
                    part.text for part in response.candidates[0].content.parts
                    if hasattr(part, "text")
                )
            except APIError as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    delay = 2 ** attempt
                    logger.warning("Gemini rate limit (attempt %d/3), retrying in %ds: %s", attempt + 1, delay, e)
                    await asyncio.sleep(delay)
                    if attempt == 2:
                        raise
                else:
                    raise
        raise RuntimeError("Gemini API call failed after 3 retries")

    async def _analyze_with_retry(
        self,
        prompt: str,
        video_part: types.Part,
    ) -> AnalysisResultSchema:
        for attempt in range(2):
            try:
                text = await self._api_call(prompt, video_part)
                return AnalysisResultSchema.model_validate_json(text)
            except ValidationError as e:
                if attempt == 0:
                    prompt += f"\n\nPrevious response was invalid: {e}. Fix the JSON."
                    logger.warning("Gemini Pydantic validation failed, retrying: %s", e)
                else:
                    raise
        raise RuntimeError("Gemini analysis failed after Pydantic retry")

    async def analyze(self, temp_clip_path: Path, duration_sec: float = 5.0) -> AnalysisResult:
        size = os.path.getsize(temp_clip_path)
        uploaded_name: str | None = None
        prompt = GEMINI_PROMPT

        try:
            if size < 20 * 1024 * 1024:
                video_part = types.Part.from_bytes(
                    data=temp_clip_path.read_bytes(),
                    mime_type="video/mp4",
                )
            else:
                uploaded = await asyncio.to_thread(
                    self.client.files.upload,
                    file=str(temp_clip_path),
                    config={"display_name": os.path.basename(temp_clip_path)},
                )
                uploaded_name = uploaded.name

                deadline = asyncio.get_event_loop().time() + 60
                while True:
                    f = await asyncio.to_thread(
                        self.client.files.get, name=uploaded_name
                    )
                    if f.state == "ACTIVE":
                        break
                    if asyncio.get_event_loop().time() > deadline:
                        raise TimeoutError(f"File API activation timed out for {uploaded_name}")
                    await asyncio.sleep(1)

                video_part = types.Part.from_uri(
                    file_uri=f.uri,
                    mime_type="video/mp4",
                )

            schema = await self._analyze_with_retry(prompt, video_part)
            return AnalysisResult(
                analysis=schema,
                backend="gemini",
                cache_hit=False,
            )

        finally:
            if uploaded_name:
                try:
                    await asyncio.to_thread(
                        self.client.files.delete, name=uploaded_name
                    )
                except Exception as e:
                    logger.warning("Failed to delete File API upload %s: %s", uploaded_name, e)
