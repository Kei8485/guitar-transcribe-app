from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ScaleType = Literal["major", "minor", "majorPent", "minorPent", "blues"]
TrackName = Literal["Lead", "Rhythm"]


@dataclass(slots=True)
class RawNote:
    """Intermediate note detected by audio transcription (in seconds)."""

    pitch: int
    start_sec: float
    end_sec: float
    confidence: float

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


class Note(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    string: int = Field(ge=1, le=6)
    fret: int = Field(ge=0, le=24)
    pitch: int = Field(ge=20, le=108)
    confidence: float = Field(ge=0.0, le=1.0)
    tie: bool | None = None
    hammer_on: bool | None = Field(default=None, alias="hammerOn")
    slide: Literal["legato", "shift"] | None = None
    bend: Literal[2, 4] | None = None
    harmonic: Literal["pinch", "natural"] | None = None
    vibrato: bool | None = None
    palm_mute: bool | None = Field(default=None, alias="palmMute")


class Beat(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    duration: Literal[1, 2, 4, 8, 16, 32]
    dotted: bool | None = None
    tuplet: Literal[3] | None = None
    rest: bool | None = None
    notes: list[Note] = Field(default_factory=list)


class Bar(BaseModel):
    beats: list[Beat] = Field(default_factory=list)


class Track(BaseModel):
    name: TrackName
    instrument: int = Field(default=29, ge=0, le=127)
    bars: list[Bar] = Field(default_factory=list)


class KeyInfo(BaseModel):
    tonic: str
    scale: ScaleType
    confidence: float = Field(ge=0.0, le=1.0)


class TempoInfo(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    bpm: float = Field(gt=0.0)
    offset_sec: float = Field(default=0.0, alias="offsetSec")


class SyncPoint(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    bar: int = Field(ge=0)
    time_sec: float = Field(ge=0.0, alias="timeSec")


class Phrase(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    index: int = Field(ge=1)
    start_bar: int = Field(ge=0, alias="startBar")
    end_bar: int = Field(ge=0, alias="endBar")


class Score(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    version: Literal[1] = 1
    title: str
    tuning: list[int] = Field(min_length=6, max_length=6)
    tuning_name: str = Field(alias="tuningName")
    capo: int = Field(default=0, ge=0, le=12)
    key: KeyInfo | None = None
    tempo: TempoInfo
    time_signature: tuple[int, int] = Field(default=(4, 4), alias="timeSignature")
    sync_points: list[SyncPoint] = Field(default_factory=list, alias="syncPoints")
    phrases: list[Phrase] = Field(default_factory=list)
    tracks: list[Track] = Field(default_factory=list)
