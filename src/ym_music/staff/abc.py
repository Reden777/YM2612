"""ABC Music Notation (.abc) parser and exporter."""

from __future__ import annotations

import re

from ym_music.song import (
    ChannelKind,
    ChipType,
    NoteEvent,
    Song,
    TempoChange,
    TimeSignature,
    Track,
)
from ym_music.theory import (
    NATURAL_SEMITONES,
    NOTE_NAMES_SHARP,
    key_signature_accidentals,
)


def _parse_fraction(text: str, default: float = 0.5) -> float:
    text = text.strip()
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        num = float(num_s) if num_s.strip() else 1.0
        den = float(den_s) if den_s.strip() else 2.0
        return (num / den) if den != 0 else default
    try:
        return float(text)
    except ValueError:
        return default


def _parse_abc_length_suffix(s: str, pos: int) -> tuple[float, int]:
    """Parse ABC duration multiplier suffix: '2', '/2', '/', '3/2', '//'."""
    n = len(s)
    num_start = pos
    while pos < n and s[pos].isdigit():
        pos += 1
    num = int(s[num_start:pos]) if pos > num_start else 1

    if pos < n and s[pos] == "/":
        slashes = 0
        while pos < n and s[pos] == "/":
            slashes += 1
            pos += 1
        den_start = pos
        while pos < n and s[pos].isdigit():
            pos += 1
        if pos > den_start:
            den = int(s[den_start:pos])
        else:
            den = 1 << slashes
        return (num / float(den), pos)
    return (float(num), pos)


def _parse_abc_pitch_token(
    s: str,
    pos: int,
    key_acc: dict[str, int],
    bar_acc: dict[tuple[str, int], int],
) -> tuple[int, int]:
    """Parse optional accidentals (^, ^^, _, __, =) + note letter + octave marks (',)."""
    n = len(s)
    explicit_acc: int | None = None
    if pos < n and s[pos] in "^_=":
        ch = s[pos]
        if ch == "=":
            explicit_acc = 0
            pos += 1
        elif ch == "^":
            explicit_acc = 1
            pos += 1
            if pos < n and s[pos] == "^":
                explicit_acc = 2
                pos += 1
        elif ch == "_":
            explicit_acc = -1
            pos += 1
            if pos < n and s[pos] == "_":
                explicit_acc = -2
                pos += 1

    letter = s[pos]
    pos += 1
    # ABC standard: C..B = octave 4 (C4..B4), c..b = octave 5 (C5..B5)
    octave = 5 if letter.islower() else 4
    while pos < n and s[pos] in "',":
        if s[pos] == "'":
            octave += 1
        else:
            octave -= 1
        pos += 1

    step = letter.upper()
    if explicit_acc is not None:
        bar_acc[(step, octave)] = explicit_acc
        acc = explicit_acc
    elif (step, octave) in bar_acc:
        acc = bar_acc[(step, octave)]
    else:
        acc = key_acc.get(step, 0)

    midi = max(0, min(127, (octave + 1) * 12 + NATURAL_SEMITONES[step] + acc))
    return (midi, pos)


def _expand_abc_repeats(body: str) -> str:
    """Expand standard ABC repeat sections `|: ... :|` and `::`."""
    # Convert `::` shorthand into `:| |:`
    body = body.replace("::", ":| |:")
    # Replace repeat blocks |: ... :|
    def repl(m: re.Match[str]) -> str:
        inner = m.group(1)
        return f" {inner} | {inner} "

    expanded = re.sub(r"\|:(.*?):\|", repl, body, flags=re.DOTALL)
    # Handle leading implicit repeat `... :|` without matching `|:`
    if ":|" in expanded:
        parts = expanded.split(":|")
        rebuilt: list[str] = []
        for i, p in enumerate(parts):
            if i < len(parts) - 1:
                rebuilt.append(p + " | " + p)
            else:
                rebuilt.append(p)
        expanded = " | ".join(rebuilt)
    return expanded


def parse_abc(
    text: str,
    chip: ChipType = ChipType.YM2612,
    a4_hz: float = 440.0,
) -> Song:
    """Parse an ABC notation tune (single or multi-voice) into a Song."""
    title = "Untitled ABC"
    author = ""
    key_sig = "C"
    meter_num, meter_den = 4, 4
    unit_beats: float | None = None  # In quarter-note beats (L:1/8 -> 0.5 beat)
    bpm = 120.0
    voice_bodies: dict[str, list[str]] = {}
    voice_meta: dict[str, dict[str, str]] = {}
    current_voice = "1"

    for raw_line in text.splitlines():
        # Strip % comments
        line = raw_line.split("%", 1)[0].strip()
        if not line:
            continue

        # Header lines X:, T:, C:, M:, L:, Q:, K:, V:
        if len(line) >= 2 and line[1] == ":" and line[0].isalpha():
            field = line[0]
            val = line[2:].strip()
            if field == "T" and title == "Untitled ABC":
                title = val
            elif field == "C":
                author = val
            elif field == "M":
                if val == "C":
                    meter_num, meter_den = 4, 4
                elif val == "C|":
                    meter_num, meter_den = 2, 2
                elif "/" in val:
                    p1, p2 = val.split("/", 1)
                    if p1.strip().isdigit() and p2.strip().isdigit():
                        meter_num, meter_den = int(p1), int(p2)
            elif field == "L":
                # Convert whole-note fraction to quarter-note beats (1/4 -> 1.0, 1/8 -> 0.5)
                unit_beats = _parse_fraction(val, 0.125) * 4.0
            elif field == "Q":
                if "=" in val:
                    lhs, rhs = val.split("=", 1)
                    ref_beats = _parse_fraction(lhs, 0.25) * 4.0
                    try:
                        bpm = float(rhs.strip()) * ref_beats
                    except ValueError:
                        pass
                else:
                    try:
                        bpm = float(val)
                    except ValueError:
                        pass
            elif field == "K":
                # Extract key root + minor marker (e.g. "Dm", "G maj", "F#m", "Bb")
                km = re.match(r"^([A-Ga-g][#b]?)\s*(m(?:in(?:or)?)?)?", val)
                if km:
                    key_sig = km.group(1)[0].upper() + km.group(1)[1:] + ("m" if km.group(2) else "")
            elif field == "V":
                parts = val.split()
                if parts:
                    current_voice = parts[0]
                    meta = voice_meta.setdefault(current_voice, {})
                    for tok in parts[1:]:
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            meta[k.lower()] = v.strip('"')
            continue

        voice_bodies.setdefault(current_voice, []).append(line)

    if unit_beats is None:
        # ABC default: L:1/8 if meter < 3/4, else L:1/8 (standard 0.5 beat for 4/4 & 6/8)
        unit_beats = 0.5 if (meter_num / float(meter_den)) < 0.75 else 0.5

    key_acc = key_signature_accidentals(key_sig)
    tracks: list[Track] = []
    next_ch = 0

    for vid, body_lines in voice_bodies.items():
        body = _expand_abc_repeats(" ".join(body_lines))
        # Remove inline chord annotations "Cmaj7" and decorations !f!
        body = re.sub(r'"[^"]*"', " ", body)
        body = re.sub(r"![^!]*!", " ", body)

        events: list[NoteEvent] = []
        bar_acc: dict[tuple[str, int], int] = {}
        beat = 0.0
        pos = 0
        n = len(body)
        broken_next_scale = 1.0
        tie_prev = False

        while pos < n:
            ch = body[pos]
            if ch.isspace():
                pos += 1
                continue

            # Bar line resets measure-scoped accidentals
            if ch == "|":
                bar_acc.clear()
                pos += 1
                while pos < n and body[pos] in "|]:":
                    pos += 1
                continue

            # Tie
            if ch == "-":
                tie_prev = True
                pos += 1
                continue

            # Broken rhythm operators ('>' = 3/2 then 1/2, '<' = 1/2 then 3/2)
            if ch in (">", "<"):
                if events:
                    factor = 1.5 if ch == ">" else 0.5
                    old_d = events[-1].duration
                    new_d = old_d * factor
                    beat += new_d - old_d
                    events[-1].duration = new_d
                broken_next_scale = 0.5 if ch == ">" else 1.5
                pos += 1
                continue

            # Rest (z, x, Z)
            if ch in ("z", "x", "Z"):
                pos += 1
                mult, pos = _parse_abc_length_suffix(body, pos)
                dur = (meter_num * (4.0 / meter_den) * mult) if ch == "Z" else (unit_beats * mult * broken_next_scale)
                beat += dur
                broken_next_scale = 1.0
                tie_prev = False
                continue

            # Chord [CEG]2
            if ch == "[":
                # Skip inline header fields like [K:G] or [M:3/4]
                if pos + 2 < n and body[pos + 2] == ":":
                    end_i = body.find("]", pos)
                    pos = (end_i + 1) if end_i >= 0 else n
                    continue
                pos += 1
                pitches: list[int] = []
                while pos < n and body[pos] != "]":
                    if body[pos] in "^_=ABCDEFGabcdefg":
                        midi, pos = _parse_abc_pitch_token(body, pos, key_acc, bar_acc)
                        pitches.append(midi)
                    else:
                        pos += 1
                if pos < n and body[pos] == "]":
                    pos += 1
                mult, pos = _parse_abc_length_suffix(body, pos)
                dur = max(1e-4, unit_beats * mult * broken_next_scale)
                for midi in pitches:
                    events.append(NoteEvent(start=beat, duration=dur, pitch=midi, velocity=100))
                beat += dur
                broken_next_scale = 1.0
                tie_prev = False
                continue

            # Single note
            if ch in "^_=ABCDEFGabcdefg":
                midi, pos = _parse_abc_pitch_token(body, pos, key_acc, bar_acc)
                mult, pos = _parse_abc_length_suffix(body, pos)
                dur = max(1e-4, unit_beats * mult * broken_next_scale)
                if tie_prev and events and events[-1].pitch == midi:
                    events[-1].duration += dur
                else:
                    events.append(NoteEvent(start=beat, duration=dur, pitch=midi, velocity=100, tie_from_prev=tie_prev))
                beat += dur
                broken_next_scale = 1.0
                tie_prev = False
                continue

            pos += 1

        meta = voice_meta.get(vid, {})
        clef = meta.get("clef", "bass" if (events and sum(e.pitch for e in events) / len(events) < 57) else "treble")
        if next_ch < 6:
            kind = ChannelKind.FM
            ch_idx = next_ch
        elif chip == ChipType.YM2608:
            kind = ChannelKind.SSG
            ch_idx = (next_ch - 6) % 3
        else:
            kind = ChannelKind.FM
            ch_idx = next_ch % 6
        next_ch += 1

        tracks.append(
            Track(
                name=meta.get("name", f"Voice {vid}"),
                channel_kind=kind,
                channel_index=ch_idx,
                patch=2 if clef == "bass" else 0,
                clef=clef,
                events=events,
            )
        )

    song = Song(
        title=title,
        author=author,
        chip=chip,
        a4_hz=a4_hz,
        tempo_changes=[TempoChange(0.0, bpm)],
        time_signatures=[TimeSignature(0.0, meter_num, meter_den)],
        key_signature=key_sig,
        tracks=tracks,
    )
    song.sort_events()
    return song


def _midi_to_abc_pitch(midi: int) -> str:
    octave = (midi // 12) - 1
    name = NOTE_NAMES_SHARP[midi % 12]
    acc = "^" if "#" in name else ""
    step = name[0]
    if octave <= 4:
        return f"{acc}{step}" + ("," * (4 - octave))
    return f"{acc}{step.lower()}" + ("'" * (octave - 5))


def export_abc(song: Song) -> str:
    """Export a Song to clean ABC notation."""
    ts = song.time_signatures[0] if song.time_signatures else TimeSignature(0.0, 4, 4)
    lines = [
        "X:1",
        f"T:{song.title}",
    ]
    if song.author:
        lines.append(f"C:{song.author}")
    lines.extend(
        [
            f"M:{ts.numerator}/{ts.denominator}",
            "L:1/8",
            f"Q:1/4={round(song.bpm_at(0.0))}",
            f"K:{song.key_signature or 'C'}",
        ]
    )

    beats_per_bar = ts.numerator * (4.0 / ts.denominator)
    pitched = [t for t in song.tracks if t.channel_kind in (ChannelKind.FM, ChannelKind.SSG)]
    for idx, trk in enumerate(pitched, start=1):
        lines.append(f'V:{idx} clef={trk.clef} name="{trk.name}"')
        tokens: list[str] = []
        cursor = 0.0
        bar_accum = 0.0
        for ev in sorted(trk.events, key=lambda e: (e.start, e.pitch)):
            if ev.start > cursor + 0.05:
                gap_eighths = max(1, round((ev.start - cursor) * 2.0))
                tokens.append(f"z{gap_eighths if gap_eighths != 1 else ''}")
                bar_accum += gap_eighths * 0.5
                cursor = ev.start
            eighths = max(1, round(ev.duration * 2.0))
            suffix = str(eighths) if eighths != 1 else ""
            tokens.append(f"{_midi_to_abc_pitch(ev.pitch)}{suffix}")
            bar_accum += eighths * 0.5
            cursor = max(cursor, ev.start + eighths * 0.5)
            if bar_accum >= beats_per_bar - 0.05:
                tokens.append("|")
                bar_accum = 0.0
        lines.append(" ".join(tokens) + " |]")

    return "\n".join(lines) + "\n"
