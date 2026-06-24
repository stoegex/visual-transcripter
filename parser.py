from __future__ import annotations

import logging
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

from models import ClipJob, SequenceMeta

logger = logging.getLogger(__name__)


def _has_time_remap(clipitem: ET.Element) -> bool:
    for f in clipitem.findall("filter/effect"):
        eid = f.findtext("effectid")
        if eid == "timeremap":
            return True
    return False


def _unquote_path(url: str) -> str:
    decoded = urllib.parse.unquote(url)
    if decoded.startswith("file://localhost/"):
        decoded = decoded[len("file://localhost/"):]
    elif decoded.startswith("file:///"):
        decoded = decoded[len("file:///"):]
    elif decoded.startswith("file://"):
        decoded = decoded[len("file://"):]
    return decoded


def _text(el: ET.Element | None, default: str | None = None) -> str | None:
    if el is None:
        return default
    return el.text or default


def _int(el: ET.Element | None, default: int = 0) -> int:
    if el is None:
        return default
    try:
        return int(el.text or "0")
    except (ValueError, TypeError):
        return default


def _float(el: ET.Element | None, default: float = 0.0) -> float:
    if el is None:
        return default
    try:
        return float(el.text or "0")
    except (ValueError, TypeError):
        return default


def _extract_label(clipitem: ET.Element) -> str | None:
    labels = clipitem.find("labels")
    if labels is None:
        return None
    label2 = labels.findtext("label2")
    if label2 and label2.strip():
        return label2.strip()
    return None


def parse(xml_path: str | Path) -> tuple[SequenceMeta, list[ClipJob]]:
    xml_path = Path(xml_path)
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    sequence = root.find("sequence")
    if sequence is None:
        raise ValueError("No <sequence> element found in XML")

    seq_name = _text(sequence.find("name"), "unnamed")
    seq_timebase = _float(sequence.find("rate/timebase"), 25.0)
    seq_duration = _int(sequence.find("duration"), 0)
    seq_label = _text(sequence.find("labels/label2"))

    meta = SequenceMeta(
        name=seq_name,
        timebase=seq_timebase,
        duration_frames=seq_duration,
        label=seq_label,
    )

    clips: list[ClipJob] = []
    for clipitem in sequence.iter("clipitem"):
        clip_id = clipitem.get("id", "")
        name = _text(clipitem.find("name"), "")

        clip_timebase = _float(clipitem.find("rate/timebase"), seq_timebase)
        start_frame = _int(clipitem.find("start"))
        end_frame = _int(clipitem.find("end"))
        in_frame = _int(clipitem.find("in"))
        out_frame = _int(clipitem.find("out"))

        file_elem = clipitem.find("file")
        if file_elem is None:
            logger.warning("clip %s has no <file> element, skipping", clip_id)
            continue

        pathurl = _text(file_elem.find("pathurl"), "")
        source_path = _unquote_path(pathurl)

        if not source_path:
            logger.warning("clip %s has empty source path, skipping", clip_id)
            continue

        src_timebase = _float(file_elem.find("rate/timebase"), clip_timebase)

        has_remap = _has_time_remap(clipitem)

        if has_remap:
            actual_in = in_frame / src_timebase if src_timebase > 0 else in_frame / clip_timebase
            actual_out = out_frame / src_timebase if src_timebase > 0 else out_frame / clip_timebase
        elif src_timebase != clip_timebase and not has_remap:
            actual_in = in_frame / clip_timebase if clip_timebase > 0 else in_frame / 25.0
            actual_out = out_frame / clip_timebase if clip_timebase > 0 else out_frame / 25.0
        else:
            actual_in = in_frame / clip_timebase if clip_timebase > 0 else in_frame / 25.0
            actual_out = out_frame / clip_timebase if clip_timebase > 0 else out_frame / 25.0

        duration_sec = actual_out - actual_in

        label = _extract_label(clipitem)

        filename = _text(file_elem.find("name"), name)

        job = ClipJob(
            id=clip_id,
            source=source_path,
            filename=filename,
            timeline_start_frame=start_frame,
            timeline_end_frame=end_frame,
            source_in_frame=in_frame,
            source_out_frame=out_frame,
            source_timebase=src_timebase,
            clip_timebase=clip_timebase,
            duration_sec=round(duration_sec, 3),
            label=label,
            has_time_remap=has_remap,
        )

        clips.append(job)
        logger.info(
            "parsed %s | src_tb=%.0f clip_tb=%.0f remap=%s in=%d out=%d start_sec=%.3f dur=%.3f",
            clip_id, src_timebase, clip_timebase, has_remap,
            in_frame, out_frame, actual_in, duration_sec,
        )

    return meta, clips
