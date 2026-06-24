from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ShotType(str, Enum):
    WIDE = "wide"
    MEDIUM = "medium"
    CLOSEUP = "closeup"
    EXTREME_CLOSEUP = "extreme_closeup"
    ESTABLISHING = "establishing"
    AERIAL = "aerial"
    POV = "pov"
    DETAIL = "detail"


class CameraMovement(str, Enum):
    STATIC = "static"
    PAN = "pan"
    TILT = "tilt"
    HANDHELD = "handheld"
    DRONE = "drone"
    GIMBAL = "gimbal"
    DOLLY = "dolly"
    ZOOM = "zoom"


class Subject(str, Enum):
    PERSON = "person"
    GROUP = "group"
    VEHICLE = "vehicle"
    ANIMAL = "animal"
    NATURE = "nature"
    BUILDING = "building"
    TEXT = "text"
    NONE = "none"


class VOSpace(str, Enum):
    ROOM_FOR_VO = "room_for_vo"
    PARTIAL = "partial"
    NO_ROOM = "no_room"
    AMBIENT_ONLY = "ambient_only"


class Action(str, Enum):
    WALKING = "walking"
    TALKING = "talking"
    DRIVING = "driving"
    CYCLING = "cycling"
    STANDING = "standing"
    RUNNING = "running"
    GESTURING = "gesturing"
    COOKING = "cooking"
    PLAYING = "playing"
    MEASURING = "measuring"
    NONE = "none"
    OTHER = "other"


class Mood(str, Enum):
    ENERGETIC = "energetic"
    CALM = "calm"
    DRAMATIC = "dramatic"
    JOYFUL = "joyful"
    NEUTRAL = "neutral"
    TENSE = "tense"


class AnalysisResultSchema(BaseModel):
    summary: str = Field(description="1-sentence description of the clip")
    shot: ShotType = Field(default=ShotType.MEDIUM)
    movement: str = Field(default="static")
    mood: Mood = Field(default=Mood.NEUTRAL)
    subject: str = Field(default="")
    action: str = Field(default="")
    vo_space: VOSpace | None = Field(default=None)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


@dataclass
class ClipJob:
    id: str
    source: str
    filename: str
    timeline_start_frame: int
    timeline_end_frame: int
    source_in_frame: int
    source_out_frame: int
    source_timebase: float
    clip_timebase: float
    duration_sec: float
    label: str | None
    has_time_remap: bool = False

    def cache_key(self, backend: str) -> str:
        raw = f"{self.source}|{self.source_in_frame}|{self.source_out_frame}|{backend}"
        return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class SequenceMeta:
    name: str
    timebase: float
    duration_frames: int
    label: str | None = None


@dataclass
class AnalysisResult:
    analysis: AnalysisResultSchema
    backend: str
    cache_hit: bool = False


@dataclass
class ClipResult:
    id: str
    source: str
    filename: str
    timeline_start_frame: int
    timeline_end_frame: int
    source_in_frame: int
    source_out_frame: int
    source_timebase: float
    duration_sec: float
    label: str | None
    has_time_remap: bool
    analysis: AnalysisResultSchema | None = None
    backend: str | None = None
    cache_hit: bool = False
    audio_analyzed: bool = True
    error: str | None = None


@dataclass
class OutputDocument:
    sequence: SequenceMeta
    clips: list[ClipResult] = field(default_factory=list)
