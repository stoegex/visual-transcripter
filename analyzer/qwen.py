from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path

import numpy as np
import torch
from pydantic import ValidationError
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

from analyzer.base import VideoAnalyzer
from models import AnalysisResult, AnalysisResultSchema

logger = logging.getLogger(__name__)

QWEN_PROMPT = """Analyze this video clip and return a JSON object with these fields:
- summary: brief description of what happens (1 sentence, English)
- shot: "wide" | "medium" | "closeup" | "extreme_closeup" | "establishing" | "aerial" | "pov" | "detail"
  (aerial = drone top-down; pov = first-person/helmet cam; detail = macro/extreme closeup)
- movement: "static" | "pan" | "tilt" | "handheld" | "drone" | "gimbal" | "dolly" | "zoom"
  (infer from motion in the video)
- mood: "energetic" | "calm" | "dramatic" | "joyful" | "neutral" | "tense"

Return ONLY valid JSON, no markdown, no explanation."""


MAX_FRAMES = 6
MAX_PIXELS = 768 * 28 * 28
FRAME_HEIGHT = 560

PRESETS = {
    "speed":    {"strategy": "first",      "frame_h": 448, "max_pixels": 512 * 28 * 28},
    "balanced": {"strategy": "first_last", "frame_h": 560, "max_pixels": 768 * 28 * 28},
    "quality":  {"strategy": "first_last", "frame_h": 672, "max_pixels": 1280 * 28 * 28},
}


def _frame_count(duration_sec: float, strategy: str = "first") -> int:
    if strategy == "first":
        return 1
    if strategy == "first_last":
        return 2
    return max(3, min(MAX_FRAMES, round(duration_sec * 0.6) + 2))


def _resize_frames(frames: np.ndarray, target_h: int = FRAME_HEIGHT) -> np.ndarray:
    h, w = frames.shape[1], frames.shape[2]
    if h <= target_h:
        return frames
    scale = target_h / h
    target_w = max(1, round(w * scale))
    from PIL import Image
    out = []
    for f in frames:
        img = Image.fromarray(f)
        img = img.resize((target_w, target_h), Image.LANCZOS)
        out.append(np.array(img))
    return np.stack(out)


def _load_video_frames(video_path: str, num_frames: int, strategy: str = "first", target_h: int = 560) -> np.ndarray:
    import decord
    vr = decord.VideoReader(video_path)
    total = len(vr)
    if strategy == "first":
        indices = [0]
    elif strategy == "first_last":
        indices = [0, total - 1]
    elif total <= num_frames:
        indices = list(range(total))
    else:
        step = (total - 1) / (num_frames - 1)
        indices = [round(i * step) for i in range(num_frames)]
        indices[-1] = total - 1
    frames = vr.get_batch(indices).asnumpy()
    frames = _resize_frames(frames)
    return frames


class QwenAnalyzer(VideoAnalyzer):
    name = "qwen"

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", preset: str = "balanced"):
        self.model_id = model_id
        self.preset = preset
        cfg = PRESETS.get(preset, PRESETS["balanced"])
        self.frame_strategy = cfg["strategy"]
        self._frame_h = cfg["frame_h"]
        self._max_pixels = cfg["max_pixels"]
        self.name = f"qwen_{preset}"
        self._model = None
        self._processor = None
        self._load_lock = asyncio.Lock()
        self._infer_lock = asyncio.Lock()

    def _load_model(self):
        logger.info("Loading Qwen2.5-VL model from %s ...", self.model_id)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device_map = "cuda" if torch.cuda.is_available() else None
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            dtype=dtype,
            device_map=device_map,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True,
        )
        dev = self._model.device if hasattr(self._model, "device") else "cpu"
        logger.info("Qwen2.5-VL model loaded on %s", dev)

    async def _ensure_loaded(self):
        if self._model is not None:
            return
        async with self._load_lock:
            if self._model is not None:
                return
            await asyncio.to_thread(self._load_model)

    async def analyze(self, temp_clip_path: Path, duration_sec: float = 5.0) -> AnalysisResult:
        await self._ensure_loaded()

        count = _frame_count(duration_sec, self.frame_strategy)
        fps = count / duration_sec if duration_sec > 0 else 1.0
        logger.info("analyzing %.1fs clip [%s] %.1f fps (%d frames, %dpx, max_px=%d)",
                    duration_sec, self.preset, fps, count, self._frame_h, self._max_pixels)

        video_path = str(temp_clip_path.resolve())
        prompt = QWEN_PROMPT

        for attempt in range(2):
            try:
                frames = await asyncio.to_thread(_load_video_frames, video_path, count, self.frame_strategy, self._frame_h)

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": frames, "fps": fps},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]

                text = self._processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = self._processor(
                    text=[text],
                    videos=[frames],
                    return_tensors="pt",
                    max_pixels=self._max_pixels,
                )
                inputs = inputs.to(self._model.device)

                async with self._infer_lock:
                    with torch.no_grad():
                        generated_ids = self._model.generate(
                            **inputs,
                            max_new_tokens=128,
                            do_sample=False,
                        )
                generated_ids_trimmed = [
                    out_ids[len(in_ids):]
                    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                response_text = self._processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]

                response_text = re.sub(r"^```(?:json)?\s*\n?", "", response_text.strip(), count=1)
                response_text = re.sub(r"\n?```\s*$", "", response_text.strip(), count=1)

                schema = AnalysisResultSchema.model_validate_json(response_text)
                schema.vo_space = None
                return AnalysisResult(
                    analysis=schema,
                    backend="qwen",
                    cache_hit=False,
                )

            except ValidationError as e:
                if attempt == 0:
                    prompt += f"\n\nPrevious response was invalid: {e}. Return ONLY the raw JSON object without markdown fences, no ```json wrapper."
                    logger.warning("Qwen Pydantic validation failed, retrying: %s", e)
                else:
                    raise

        raise RuntimeError("Qwen analysis failed after Pydantic retry")
