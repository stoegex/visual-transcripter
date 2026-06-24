from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from models import ClipJob

logger = logging.getLogger(__name__)

DEFAULT_ENCODER = "libx264"


async def _run_ffmpeg(*args: str) -> None:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + list(args)
    logger.debug("ffmpeg: %s", " ".join(cmd))
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        err_text = stderr.decode(errors="replace").strip()
        raise RuntimeError(f"FFmpeg exited {proc.returncode}: {err_text}")


async def detect_hw_encoder() -> str:
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-hide_banner", "-encoders",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    stdout, _ = await proc.communicate()
    text = stdout.decode(errors="replace")
    for name in ("h264_nvenc", "hevc_nvenc", "h264_amf", "h264_qsv"):
        if name in text:
            logger.info("detected HW encoder: %s", name)
            return name
    logger.info("no HW encoder detected, using %s", DEFAULT_ENCODER)
    return DEFAULT_ENCODER


async def extract_clip(
    job: ClipJob,
    output_path: Path,
    encoder: str,
    include_audio: bool = True,
) -> None:
    if job.has_time_remap:
        start_sec = job.source_in_frame / job.source_timebase if job.source_timebase > 0 else 0.0
    else:
        timebase = job.clip_timebase if job.clip_timebase > 0 else 25.0
        start_sec = job.source_in_frame / timebase

    args: list[str] = [
        "-ss", str(round(start_sec, 3)),
        "-i", job.source,
        "-to", str(round(job.duration_sec, 3)),
        "-c:v", encoder,
        "-preset", "fast",
        "-crf", "23",
        "-vf", "scale=-2:720",
        "-pix_fmt", "yuv420p",
    ]

    if not include_audio:
        args.extend(["-an"])
    else:
        args.extend(["-c:a", "aac", "-b:a", "128k"])

    args.append(str(output_path))

    output_path.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(2):
        try:
            await _run_ffmpeg(*args)
            return
        except RuntimeError as e:
            if attempt == 0:
                logger.warning("FFmpeg extract attempt 1 failed for %s: %s, retrying", job.id, e)
            else:
                raise

    raise RuntimeError(f"FFmpeg extract failed after 2 attempts for {job.id}")
