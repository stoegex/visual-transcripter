from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from models import AnalysisResult


class VideoAnalyzer(ABC):
    name: str = "unknown"

    @abstractmethod
    async def analyze(self, temp_clip_path: Path, duration_sec: float = 5.0) -> AnalysisResult:
        ...
