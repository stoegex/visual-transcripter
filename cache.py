from __future__ import annotations

import json
import logging
from pathlib import Path

from models import AnalysisResult, AnalysisResultSchema, ClipJob

logger = logging.getLogger(__name__)


def _cache_path(job: ClipJob, backend: str, cache_dir: Path) -> Path:
    key = job.cache_key(backend)
    return cache_dir / f"{key}.json"


def check(job: ClipJob, backend: str, cache_dir: Path) -> AnalysisResult | None:
    path = _cache_path(job, backend, cache_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        schema = AnalysisResultSchema.model_validate(data["analysis"])
        return AnalysisResult(
            analysis=schema,
            backend=data.get("backend", backend),
            cache_hit=True,
        )
    except Exception as e:
        logger.warning("cache read failed for %s: %s", path.name, e)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def write(job: ClipJob, backend: str, result: AnalysisResult, cache_dir: Path) -> None:
    path = _cache_path(job, backend, cache_dir)
    data = {
        "analysis": result.analysis.model_dump(),
        "backend": backend,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
