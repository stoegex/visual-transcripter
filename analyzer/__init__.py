from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from models import AnalysisResult


class VideoAnalyzer(ABC):
    @abstractmethod
    async def analyze(self, temp_clip_path: Path) -> AnalysisResult:
        ...
