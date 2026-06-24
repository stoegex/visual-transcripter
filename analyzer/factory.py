from __future__ import annotations

from analyzer.base import VideoAnalyzer
from analyzer.gemini import GeminiAnalyzer
from analyzer.qwen import QwenAnalyzer
from config import Config


def get_analyzer(name: str, config: Config, api_key: str | None = None) -> VideoAnalyzer:
    if name == "gemini":
        if not api_key:
            raise ValueError("API key is required for Gemini backend")
        return GeminiAnalyzer(api_key=api_key, model=config.gemini_model)
    elif name == "qwen":
        return QwenAnalyzer(model_id=config.qwen_model_id, preset=config.qwen_frame_strategy)
    else:
        raise ValueError(f"Unknown backend: {name}")
