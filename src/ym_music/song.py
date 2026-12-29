"""Unified Song / Track / NoteEvent intermediate representation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum

from ym_music.patches import FMPatch, get_patch
from ym_music.theory import YM2608_CLOCK, YM2612_CLOCK_NTSC


class ChipType(str, Enum):
    """Target Yamaha FM sound chip."""

    YM2612 = "ym2612"  # OPN2: 6ch 4-op FM + Ch6 DAC (Mega Drive / Genesis)
    YM2608 = "ym2608"  # OPNA: 6ch 4-op FM + 3ch SSG + 6ch Rhythm + ADPCM (PC-9801)


class ChannelKind(str, Enum):
    """Logical sound channel type."""

    FM = "fm"          # Channels 0..5 on YM2612 & YM2608
    SSG = "ssg"        # Channels 0..2 on YM2608 (AY-3-8910 compatible)
    RHYTHM = "rhythm"  # 6-voice RSS percussion on YM2608
    DAC = "dac"        # Channel 6 8-bit PCM DAC on YM2612


class RhythmInstrument(IntEnum):
    """YM2608 RSS Rhythm voice indices (register 0x10 bit positions)."""

    BD = 0   # Bass Drum
    SD = 1   # Snare Drum
    TOP = 2  # Top Cymbal
    HH = 3   # Hi-Hat
    TOM = 4  # Tom-Tom
    RIM = 5  # Rim Shot


@dataclass
class NoteEvent:
    """Single musical event positioned in beats."""

    start: float
    duration: float
    pitch: int  # MIDI note (0..127) for FM/SSG, RhythmInstrument (0..5) or mask for RHYTHM/DAC
    velocity: int = 100
    gate: float = 0.9
    pan: int | None = None
    detune_cents: float = 0.0
    patch: int | str | None = None
    tie_from_prev: bool = False
    # Optional SSG overrides
    ssg_tone: bool = True
    ssg_noise: bool = False
    ssg_noise_period: int | None = None
    ssg_env_shape: int | None = None
    ssg_env_period: int | None = None

    def __post_init__(self) -> None:
        self.start = max(0.0, float(self.start))
        self.duration = max(1e-4, float(self.duration))
        self.velocity = max(0, min(127, int(self.velocity)))
        self.gate = max(0.05, min(1.0, float(self.gate)))
        if self.pan is not None:
            self.pan = max(0, min(3, int(self.pan)))

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass
class TempoChange:
    """Tempo event in beats per minute (quarter notes per minute)."""

    beat: float
    bpm: float

    def __post_init__(self) -> None:
        self.beat = max(0.0, float(self.beat))
        self.bpm = max(20.0, min(400.0, float(self.bpm)))


@dataclass
class TimeSignature:
    """Time signature at a beat offset."""

    beat: float = 0.0
    numerator: int = 4
    denominator: int = 4


@dataclass
class Track:
    """One voice / hardware channel track in a Song."""

    name: str
    channel_kind: ChannelKind = ChannelKind.FM
    channel_index: int = 0
    patch: int | str = 0
    pan: int = 3
    volume: int = 100
    clef: str = "treble"
    events: list[NoteEvent] = field(default_factory=list)

    def sort_events(self) -> None:
        self.events.sort(key=lambda e: (e.start, e.pitch))

    def total_beats(self) -> float:
        return max((e.end for e in self.events), default=0.0)


@dataclass
class Song:
    """Complete multi-track YM2612 / YM2608 composition."""

    title: str = "Untitled"
    author: str = ""
    notes_text: str = ""
    chip: ChipType = ChipType.YM2612
    a4_hz: float = 440.0
    clock_hz: int | None = None
    tempo_changes: list[TempoChange] = field(default_factory=lambda: [TempoChange(0.0, 120.0)])
    time_signatures: list[TimeSignature] = field(default_factory=lambda: [TimeSignature(0.0, 4, 4)])
    key_signature: str = "C"
    tracks: list[Track] = field(default_factory=list)
    custom_patches: dict[int, FMPatch] = field(default_factory=dict)
    loop_beat: float | None = None

    @property
    def effective_clock(self) -> int:
        if self.clock_hz is not None:
            return self.clock_hz
        return YM2608_CLOCK if self.chip == ChipType.YM2608 else YM2612_CLOCK_NTSC

    def _sorted_tempos(self) -> list[TempoChange]:
        if not self.tempo_changes:
            return [TempoChange(0.0, 120.0)]
        tempos = sorted(self.tempo_changes, key=lambda t: t.beat)
        if tempos[0].beat > 0.0:
            tempos.insert(0, TempoChange(0.0, tempos[0].bpm))
        return tempos

    def bpm_at(self, beat: float) -> float:
        bpm = 120.0
        for tc in self._sorted_tempos():
            if tc.beat <= beat:
                bpm = tc.bpm
            else:
                break
        return bpm

    def beat_to_seconds(self, beat: float) -> float:
        """Convert beat position to elapsed wall-clock seconds, honoring tempo map."""
        if beat <= 0.0:
            return 0.0
        tempos = self._sorted_tempos()
        elapsed = 0.0
        for i, tc in enumerate(tempos):
            seg_start = tc.beat
            seg_end = tempos[i + 1].beat if i + 1 < len(tempos) else float("inf")
            if beat <= seg_start:
                break
            delta_beats = min(beat, seg_end) - seg_start
            elapsed += delta_beats * (60.0 / tc.bpm)
            if beat <= seg_end:
                break
        return elapsed

    def seconds_to_beat(self, seconds: float) -> float:
        """Convert elapsed seconds back to beat position."""
        if seconds <= 0.0:
            return 0.0
        tempos = self._sorted_tempos()
        remaining = seconds
        for i, tc in enumerate(tempos):
            seg_start = tc.beat
            seg_end = tempos[i + 1].beat if i + 1 < len(tempos) else float("inf")
            sec_per_beat = 60.0 / tc.bpm
            if seg_end == float("inf"):
                return seg_start + remaining / sec_per_beat
            seg_duration_sec = (seg_end - seg_start) * sec_per_beat
            if remaining <= seg_duration_sec:
                return seg_start + remaining / sec_per_beat
            remaining -= seg_duration_sec
        return 0.0

    def total_beats(self) -> float:
        return max((t.total_beats() for t in self.tracks), default=0.0)

    def total_seconds(self) -> float:
        return self.beat_to_seconds(self.total_beats())

    def resolve_patch(self, patch_ref: int | str | FMPatch) -> FMPatch:
        return get_patch(patch_ref, custom_patches=self.custom_patches)

    def sort_events(self) -> None:
        self.tempo_changes.sort(key=lambda t: t.beat)
        self.time_signatures.sort(key=lambda t: t.beat)
        for track in self.tracks:
            track.sort_events()
