from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from models import AnalysisResultSchema, ClipJob, SequenceMeta
from parser import parse


SAMPLE_XML_PATH = Path(__file__).parent.parent / "visual transcriptor.xml"


@pytest.fixture
def sample_xml():
    if not SAMPLE_XML_PATH.exists():
        pytest.skip("Sample XML not found")
    return str(SAMPLE_XML_PATH)


class TestParser:
    def test_parse_sequence_meta(self, sample_xml):
        meta, clips = parse(sample_xml)
        assert isinstance(meta, SequenceMeta)
        assert meta.name == "visual transcriptor"
        assert meta.timebase == 25
        assert meta.duration_frames == 798
        assert meta.label == "Forest"

    def test_parse_all_clips(self, sample_xml):
        meta, clips = parse(sample_xml)
        assert len(clips) == 10

    def test_normal_clip_no_remap(self, sample_xml):
        meta, clips = parse(sample_xml)
        clip1 = clips[0]
        assert clip1.id == "clipitem-1"
        assert clip1.source_timebase == 25
        assert clip1.clip_timebase == 25
        assert clip1.has_time_remap is False
        assert clip1.source_in_frame == 45
        assert clip1.source_out_frame == 125
        assert abs(clip1.duration_sec - 3.2) < 0.01
        assert clip1.label == "Iris"
        assert clip1.filename == "P1042078.mov"

    def test_time_remap_clip(self, sample_xml):
        meta, clips = parse(sample_xml)
        clip2 = clips[1]
        assert clip2.id == "clipitem-2"
        assert clip2.source_timebase == 100
        assert clip2.clip_timebase == 25
        assert clip2.has_time_remap is True
        assert clip2.source_in_frame == 6167
        assert clip2.source_out_frame == 6258
        assert abs(clip2.duration_sec - 0.91) < 0.01
        assert clip2.label == "Rose"

    def test_dji_no_audio_clip(self, sample_xml):
        meta, clips = parse(sample_xml)
        clip3 = clips[2]
        assert clip3.id == "clipitem-3"
        assert clip3.source_timebase == 25
        assert clip3.filename == "DJI_20260502101748_0144_D.mp4"
        assert clip3.label == "Violet"
        assert abs(clip3.duration_sec - 2.04) < 0.01

    def test_100fps_no_remap_clip(self, sample_xml):
        meta, clips = parse(sample_xml)
        clip9 = clips[8]
        assert clip9.id == "clipitem-9"
        assert clip9.source_timebase == 100
        assert clip9.clip_timebase == 25
        assert clip9.has_time_remap is False
        assert clip9.source_in_frame == 0
        assert clip9.source_out_frame == 54
        assert abs(clip9.duration_sec - 2.16) < 0.01

    def test_100fps_no_remap_clip2(self, sample_xml):
        meta, clips = parse(sample_xml)
        clip10 = clips[9]
        assert clip10.id == "clipitem-10"
        assert clip10.source_timebase == 100
        assert clip10.clip_timebase == 25
        assert clip10.has_time_remap is False
        assert clip10.source_in_frame == 678
        assert clip10.source_out_frame == 731
        assert abs(clip10.duration_sec - 2.12) < 0.01

    def test_source_paths_are_decoded(self, sample_xml):
        meta, clips = parse(sample_xml)
        for clip in clips:
            assert not clip.source.startswith("file://")
            assert "%" not in clip.source
            assert "E:" in clip.source

    def test_clip_with_lumetri(self, sample_xml):
        meta, clips = parse(sample_xml)
        clip7 = clips[6]
        assert clip7.id == "clipitem-7"
        assert clip7.filename == "PS5X3710.mov"
        assert clip7.label == "Iris"

    def test_cache_key_includes_backend(self):
        job = ClipJob(
            id="test-1",
            source="/test/file.mp4",
            filename="file.mp4",
            timeline_start_frame=0,
            timeline_end_frame=100,
            source_in_frame=0,
            source_out_frame=100,
            source_timebase=25,
            clip_timebase=25,
            duration_sec=4.0,
            label=None,
        )
        key_gemini = job.cache_key("gemini")
        key_qwen = job.cache_key("qwen")
        assert key_gemini != key_qwen


class TestModels:
    def test_analysis_schema_valid(self):
        data = {
            "summary": "A test clip",
            "shot": "wide",
            "movement": "static",
            "mood": "neutral",
        }
        schema = AnalysisResultSchema.model_validate(data)
        assert schema.vo_space is None

    def test_analysis_schema_with_vo_space(self):
        data = {
            "summary": "A test clip",
            "shot": "wide",
            "movement": "static",
            "vo_space": "room_for_vo",
            "mood": "neutral",
        }
        schema = AnalysisResultSchema.model_validate(data)
        assert schema.vo_space == "room_for_vo"

    def test_analysis_schema_invalid_enum(self):
        data = {
            "summary": "A test clip",
            "shot": "invalid",
            "movement": "static",
            "mood": "neutral",
        }
        with pytest.raises(Exception):
            AnalysisResultSchema.model_validate(data)


class TestCache:
    def test_cache_write_and_read(self, tmp_path):
        from cache import check, write
        from models import AnalysisResult
        job = ClipJob(
            id="test-1",
            source="/test/file.mp4",
            filename="file.mp4",
            timeline_start_frame=0,
            timeline_end_frame=100,
            source_in_frame=0,
            source_out_frame=100,
            source_timebase=25,
            clip_timebase=25,
            duration_sec=4.0,
            label=None,
        )
        schema = AnalysisResultSchema(
            summary="Test",
            shot="wide",
            movement="static",
            mood="neutral",
        )
        result = AnalysisResult(analysis=schema, backend="gemini", cache_hit=False)
        write(job, "gemini", result, tmp_path)

        cached = check(job, "gemini", tmp_path)
        assert cached is not None
        assert cached.cache_hit is True
        assert cached.backend == "gemini"
        assert cached.analysis.summary == "Test"

    def test_cache_miss(self, tmp_path):
        from cache import check
        job = ClipJob(
            id="nonexistent",
            source="/test/file.mp4",
            filename="file.mp4",
            timeline_start_frame=0,
            timeline_end_frame=100,
            source_in_frame=0,
            source_out_frame=100,
            source_timebase=25,
            clip_timebase=25,
            duration_sec=4.0,
            label=None,
        )
        assert check(job, "gemini", tmp_path) is None

    def test_cache_backend_isolation(self, tmp_path):
        from cache import check, write
        from models import AnalysisResult
        job = ClipJob(
            id="test-1",
            source="/test/file.mp4",
            filename="file.mp4",
            timeline_start_frame=0,
            timeline_end_frame=100,
            source_in_frame=0,
            source_out_frame=100,
            source_timebase=25,
            clip_timebase=25,
            duration_sec=4.0,
            label=None,
        )
        schema = AnalysisResultSchema(
            summary="Test",
            shot="wide",
            movement="static",
            mood="neutral",
        )
        result = AnalysisResult(analysis=schema, backend="gemini", cache_hit=False)
        write(job, "gemini", result, tmp_path)

        assert check(job, "qwen", tmp_path) is None
