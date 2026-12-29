"""Music staff & score processing utilities (load, transpose, quantize, voice split)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from ym_music.mml import parse_mml
from ym_music.song import ChannelKind, ChipType, NoteEvent, Song, TempoChange, Track
from ym_music.staff.abc import parse_abc
from ym_music.staff.ascii_staff import parse_ascii_staff
from ym_music.staff.musicxml import load_musicxml
from ym_music.theory import midi_to_note_name


def load_score(
    path: str | Path,
    chip: ChipType | None = None,
    a4_hz: float | None = None,
) -> Song:
    """Auto-detect and load MML, MusicXML (.xml/.musicxml/.mxl), ABC (.abc), or ASCII staff/tab."""
    p = Path(path)
    ext = p.suffix.lower()

    if ext == ".mml":
        return parse_mml(p.read_text(encoding="utf-8", errors="replace"), default_chip=chip, a4_hz=a4_hz)
    if ext in (".musicxml", ".xml", ".mxl"):
        return load_musicxml(p, chip=chip or ChipType.YM2612, a4_hz=a4_hz or 440.0)
    if ext == ".abc":
        return parse_abc(p.read_text(encoding="utf-8", errors="replace"), chip=chip or ChipType.YM2612, a4_hz=a4_hz or 440.0)
    if ext in (".staff", ".tab", ".txt"):
        text = p.read_text(encoding="utf-8", errors="replace")
        # Detect if a .txt file is actually ABC or MML
        if any(line.strip().startswith("X:") for line in text.splitlines()[:5]):
            return parse_abc(text, chip=chip or ChipType.YM2612, a4_hz=a4_hz or 440.0)
        return parse_ascii_staff(text, chip=chip or ChipType.YM2612, a4_hz=a4_hz or 440.0)

    raise ValueError(f"Unsupported score file extension {ext!r} (expected .mml, .musicxml, .xml, .mxl, .abc, .staff, .tab)")


def transpose_song(song: Song, semitones: int) -> Song:
    """Return a transposed copy of `song` (pitched FM/SSG tracks only; percussion untouched)."""
    out = deepcopy(song)
    if semitones == 0:
        return out
    for trk in out.tracks:
        if trk.channel_kind in (ChannelKind.FM, ChannelKind.SSG):
            for ev in trk.events:
                ev.pitch = max(0, min(127, ev.pitch + semitones))
    return out


def quantize_song(song: Song, grid_beats: float = 0.25) -> Song:
    """Snap note start times and durations to `grid_beats` (e.g. 0.25 = 16th note)."""
    if grid_beats <= 0:
        raise ValueError("grid_beats must be positive")
    out = deepcopy(song)
    for trk in out.tracks:
        for ev in trk.events:
            ev.start = round(ev.start / grid_beats) * grid_beats
            ev.duration = max(grid_beats, round(ev.duration / grid_beats) * grid_beats)
        trk.sort_events()
    return out


def scale_tempo(song: Song, factor: float) -> Song:
    """Return a copy of `song` with all tempo events multiplied by `factor`."""
    if factor <= 0:
        raise ValueError("Tempo scale factor must be positive")
    out = deepcopy(song)
    out.tempo_changes = [
        TempoChange(tc.beat, max(20.0, min(400.0, tc.bpm * factor)))
        for tc in out.tempo_changes
    ]
    return out


def split_polyphony_to_channels(song: Song) -> Song:
    """Split polyphonic chords/overlaps on pitched tracks across hardware YM2612/YM2608 channels.

    Essential when importing grand-staff MusicXML/ABC/ASCII scores with simultaneous chords
    so every note gets its own dedicated monophonic hardware FM (or YM2608 SSG) voice!
    """
    out = deepcopy(song)
    has_dac = out.chip == ChipType.YM2612 and any(
        t.channel_kind == ChannelKind.DAC and t.events for t in out.tracks
    )
    max_fm = 5 if has_dac else 6
    max_ssg = 3 if out.chip == ChipType.YM2608 else 0

    # Pool of monophonic hardware voice lanes: (kind, ch_idx)
    available_lanes: list[tuple[ChannelKind, int]] = [(ChannelKind.FM, i) for i in range(max_fm)]
    available_lanes.extend((ChannelKind.SSG, i) for i in range(max_ssg))

    lane_end: list[float] = [-1.0] * len(available_lanes)
    lane_tracks: list[Track | None] = [None] * len(available_lanes)
    passthrough: list[Track] = []

    for trk in out.tracks:
        if trk.channel_kind in (ChannelKind.RHYTHM, ChannelKind.DAC):
            passthrough.append(trk)
            continue

        # Sort high-to-low pitch at equal timestamps so melody stays on primary channel
        sorted_evs = sorted(trk.events, key=lambda e: (e.start, -e.pitch))
        # Group into monophonic voices within this track first
        voices: list[list[NoteEvent]] = []
        voice_ends: list[float] = []
        for ev in sorted_evs:
            placed = False
            for v_i, v_end in enumerate(voice_ends):
                if v_end <= ev.start + 1e-4:
                    voices[v_i].append(ev)
                    voice_ends[v_i] = ev.end
                    placed = True
                    break
            if not placed:
                voices.append([ev])
                voice_ends.append(ev.end)

        for v_idx, v_events in enumerate(voices):
            if not v_events:
                continue
            v_start = v_events[0].start
            # Prefer a completely unused lane, otherwise first non-overlapping lane
            chosen: int | None = None
            for l_i in range(len(available_lanes)):
                if lane_tracks[l_i] is None:
                    chosen = l_i
                    break
            if chosen is None:
                for l_i in range(len(available_lanes)):
                    if lane_end[l_i] <= v_start + 1e-4:
                        chosen = l_i
                        break
            if chosen is None:
                chosen = min(range(len(available_lanes)), key=lambda i: lane_end[i])

            kind, ch_idx = available_lanes[chosen]
            if lane_tracks[chosen] is None:
                suffix = f" v{v_idx + 1}" if len(voices) > 1 else ""
                lane_tracks[chosen] = Track(
                    name=f"{trk.name}{suffix}",
                    channel_kind=kind,
                    channel_index=ch_idx,
                    patch=trk.patch,
                    pan=trk.pan,
                    volume=trk.volume,
                    clef=trk.clef,
                    events=list(v_events),
                )
            else:
                lane_tracks[chosen].events.extend(v_events)
            lane_end[chosen] = max(lane_end[chosen], max(e.end for e in v_events))

    new_tracks = [t for t in lane_tracks if t is not None] + passthrough
    out.tracks = new_tracks
    out.sort_events()
    return out


def clamp_to_chip_range(song: Song) -> Song:
    """Fold extreme out-of-range notes by octaves into clean YM2612/YM2608 hardware limits."""
    out = deepcopy(song)
    for trk in out.tracks:
        if trk.channel_kind == ChannelKind.FM:
            lo, hi = 24, 108  # C1 .. C8
        elif trk.channel_kind == ChannelKind.SSG:
            lo, hi = 36, 108  # C2 .. C8 (12-bit SSG tone divider limit ~30.5 Hz)
        else:
            continue
        for ev in trk.events:
            while ev.pitch < lo:
                ev.pitch += 12
            while ev.pitch > hi:
                ev.pitch -= 12
    return out


def summarize_song(song: Song) -> dict[str, Any]:
    """Return a structured summary of a Song's metadata, channels, and pitch statistics."""
    pitched_notes = [
        ev.pitch
        for t in song.tracks
        if t.channel_kind in (ChannelKind.FM, ChannelKind.SSG)
        for ev in t.events
    ]
    return {
        "title": song.title,
        "author": song.author,
        "chip": song.chip.value,
        "clock_hz": song.effective_clock,
        "a4_hz": song.a4_hz,
        "bpm": song.bpm_at(0.0),
        "key": song.key_signature,
        "total_beats": round(song.total_beats(), 3),
        "total_seconds": round(song.total_seconds(), 3),
        "track_count": len(song.tracks),
        "note_count": sum(len(t.events) for t in song.tracks),
        "pitch_min": midi_to_note_name(min(pitched_notes)) if pitched_notes else None,
        "pitch_max": midi_to_note_name(max(pitched_notes)) if pitched_notes else None,
        "tracks": [
            {
                "name": t.name,
                "kind": t.channel_kind.value,
                "channel": t.channel_index,
                "patch": t.patch,
                "clef": t.clef,
                "events": len(t.events),
            }
            for t in song.tracks
        ],
    }
