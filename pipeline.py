from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Callable, Awaitable

from analyzer.base import VideoAnalyzer
from cache import check as cache_check, write as cache_write
from config import Config
from ffmpeg import extract_clip, DEFAULT_ENCODER
from models import ClipJob, ClipResult

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], Awaitable[None]]


async def process_all(
    jobs: list[ClipJob],
    analyzer: VideoAnalyzer,
    config: Config,
    progress_callback: ProgressCallback | None = None,
) -> list[ClipResult]:
    semaphore = asyncio.Semaphore(config.concurrency)
    encoder = config.hw_encoder or DEFAULT_ENCODER
    backend = analyzer.name
    total = len(jobs)
    results: list[ClipResult] = [None] * total  # type: ignore

    async def process_one(idx: int, job: ClipJob) -> None:
        async with semaphore:
            base_result = ClipResult(
                id=job.id,
                source=job.source,
                filename=job.filename,
                timeline_start_frame=job.timeline_start_frame,
                timeline_end_frame=job.timeline_end_frame,
                source_in_frame=job.source_in_frame,
                source_out_frame=job.source_out_frame,
                source_timebase=job.source_timebase,
                duration_sec=job.duration_sec,
                label=job.label,
                has_time_remap=job.has_time_remap,
                audio_analyzed=(backend == "gemini"),
            )

            if progress_callback:
                await progress_callback(idx, total, "checking cache")

            cached = cache_check(job, backend, config.cache_dir)
            if cached is not None:
                base_result.analysis = cached.analysis
                base_result.backend = cached.backend
                base_result.cache_hit = True
                results[idx] = base_result
                if progress_callback:
                    await progress_callback(idx, total, "done")
                logger.info("clip %d/%d | %s | cache=hit | 0.0s", idx + 1, total, job.id)
                return

            temp_path = config.temp_dir / f"{job.id}.mp4"
            start_t = time.monotonic()

            try:
                if not os.path.exists(job.source):
                    raise FileNotFoundError(f"Source file not found: {job.source}")

                if progress_callback:
                    await progress_callback(idx, total, "extracting")

                include_audio = backend == "gemini"
                await asyncio.wait_for(
                    extract_clip(job, temp_path, encoder, include_audio=include_audio),
                    timeout=config.per_clip_timeout,
                )

                if progress_callback:
                    await progress_callback(idx, total, "analyzing")

                analysis_result = await asyncio.wait_for(
                    analyzer.analyze(temp_path, job.duration_sec),
                    timeout=config.per_clip_timeout,
                )

                cache_write(job, backend, analysis_result, config.cache_dir)

                base_result.analysis = analysis_result.analysis
                base_result.backend = analysis_result.backend
                base_result.cache_hit = analysis_result.cache_hit
                results[idx] = base_result

                elapsed = time.monotonic() - start_t
                if progress_callback:
                    await progress_callback(idx, total, "done")
                logger.info(
                    "clip %d/%d | %s | cache=miss | %.1fs",
                    idx + 1, total, job.id, elapsed,
                )

            except FileNotFoundError as e:
                base_result.error = str(e)
                results[idx] = base_result
                logger.warning("clip %d/%d | %s | skipped: %s", idx + 1, total, job.id, e)
            except asyncio.TimeoutError:
                base_result.error = "timeout"
                results[idx] = base_result
                logger.warning("clip %d/%d | %s | skipped: timeout", idx + 1, total, job.id)
            except Exception as e:
                base_result.error = str(e)
                results[idx] = base_result
                logger.error("clip %d/%d | %s | error: %s", idx + 1, total, job.id, e)
            finally:
                try:
                    if temp_path.exists():
                        temp_path.unlink()
                except OSError:
                    pass

    tasks = [process_one(i, job) for i, job in enumerate(jobs)]
    await asyncio.gather(*tasks)
    return [r for r in results if r is not None]
