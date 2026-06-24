from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llava:7b"
    gemini_model: str = "gemini-2.5-flash"
    qwen_model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    qwen_frame_strategy: str = "balanced"
    concurrency: int = 3
    per_clip_timeout: int = 300
    temp_dir: Path = field(default_factory=lambda: Path("temp"))
    cache_dir: Path = field(default_factory=lambda: Path("cache"))
    output_dir: Path = field(default_factory=lambda: Path("output"))
    hw_encoder: str | None = None

    def __post_init__(self):
        self.temp_dir = Path(self.temp_dir).resolve()
        self.cache_dir = Path(self.cache_dir).resolve()
        self.output_dir = Path(self.output_dir).resolve()
        for d in (self.temp_dir, self.cache_dir, self.output_dir):
            d.mkdir(parents=True, exist_ok=True)


_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config(
            ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llava:7b"),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        )
    return _config


def set_hw_encoder(encoder: str) -> None:
    cfg = get_config()
    cfg.hw_encoder = encoder
