"""ASCII 5-line music staff & 4-to-6 string guitar/bass tablature parser and renderer."""

from __future__ import annotations

import re

from ym_music.song import (
    ChannelKind,
    ChipType,
    NoteEvent,
    Song,
    TempoChange,
    Track,
)
from ym_music.theory import midi_to_diatonic_step, parse_note_name

# Standard string tunings (top string -> bottom string)
_GUITAR_6_STD = ("E4", "B3", "G3", "D3", "A2", "E2")
_BASS_4_STD = ("G2", "D2", "A1", "E1")
_BASS_5_STD = ("G2", "D2", "A1", "E1", "B0")

# Treble & Bass staff line pitches (top line -> bottom line)
_TREBLE_LINES = ("F5", "D5", "B4", "G4", "E4")
_BASS_LINES = ("A3", "F3", "D3", "B2", "G2")

# Notehead symbol -> duration multiplier relative to step_beats (default eighth/quarter)
_STAFF_HEAD_MULT: dict[str, float] = {
    "w": 4.0, "W": 4.0,  # Whole
    "h": 2.0, "H": 2.0, "O": 2.0,  # Half
    "q": 1.0, "Q": 1.0, "o": 1.0, "x": 1.0, "*": 1.0,  # Quarter / default
    "e": 0.5, "E": 0.5,  # Eighth
    "s": 0.25, "S": 0.25,  # Sixteenth
}

_ROW_RE = re.compile(r"^\s*([A-Ga-g][#b]?-?\d?)\s*\|(.*)$")


def _resolve_row_pitches(labels: list[str], is_tab: bool, clef: str) -> list[int]:
    """Resolve row labels (e.g. 'F5', 'E4', or 'e B G D A E' / 'G D A E') into MIDI pitches."""
    # Check if every label already has an explicit octave number (e.g. F5, E4, G2)
    if all(re.match(r"^[A-Ga-g][#b]?-?\d+$", lbl) for lbl in labels):
        return [parse_note_name(lbl) for lbl in labels]

    if is_tab:
        # Match standard guitar/bass tunings cleanly
        low = [lbl.lower() for lbl in labels]
        if len(labels) == 6 and low == ["e", "b", "g", "d", "a", "e"]:
            return [parse_note_name(n) for n in _GUITAR_6_STD]
        if len(labels) == 4 and low == ["g", "d", "a", "e"]:
            return [parse_note_name(n) for n in _BASS_4_STD]
        if len(labels) == 5 and low == ["g", "d", "a", "e", "b"]:
            return [parse_note_name(n) for n in _BASS_5_STD]
        # Generic descending tuning starting near E4 (guitar) or G2 (bass)
        start_oct = 4 if len(labels) >= 6 else 2
        pitches: list[int] = []
        prev_midi = 127
        for idx, lbl in enumerate(labels):
            octv = start_oct if idx == 0 else max(0, (prev_midi // 12) - 1)
            m = parse_note_name(f"{lbl.upper()}{octv}")
            while m >= prev_midi and octv > 0:
                octv -= 1
                m = parse_note_name(f"{lbl.upper()}{octv}")
            pitches.append(m)
            prev_midi = m
        return pitches

    # Music staff without explicit octaves: infer from treble or bass clef
    if len(labels) == 5:
        ref = _BASS_LINES if clef == "bass" else _TREBLE_LINES
        return [parse_note_name(n) for n in ref]

    # Chromatic / diatonic descending staff from top label
    top_oct = 3 if clef == "bass" else 5
    pitches = []
    prev_midi = 127
    for idx, lbl in enumerate(labels):
        octv = top_oct if idx == 0 else max(0, (prev_midi // 12) - 1)
        m = parse_note_name(f"{lbl.upper()}{octv}")
        while m >= prev_midi and octv > 0:
            octv -= 1
            m = parse_note_name(f"{lbl.upper()}{octv}")
        pitches.append(m)
        prev_midi = m
    return pitches


def parse_ascii_staff(
    text: str,
    chip: ChipType = ChipType.YM2612,
    a4_hz: float = 440.0,
) -> Song:
    """Parse either a 5+ line ASCII music staff OR 4–6 string ASCII guitar/bass tablature.

    Headers (optional, prefixed with '#'):
        # title: My Riff
        # author: Composer
        # tempo: 120
        # clef: treble | bass
        # patch: slap_bass | 0..15
        # step: 0.5   (beats per horizontal cell / note column)
        # mode: tab | staff  (auto-detected if omitted)
    """
    title = "Untitled ASCII Score"
    author = ""
    bpm = 120.0
    clef = "treble"
    patch: int | str = 0
    step_beats: float | None = None
    forced_mode: str | None = None

    systems: list[list[tuple[str, str]]] = []
    current_sys: list[tuple[str, str]] = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            if current_sys:
                systems.append(current_sys)
                current_sys = []
            continue

        if stripped.startswith("#"):
            hdr = stripped[1:].strip()
            if ":" in hdr:
                k, v = [p.strip() for p in hdr.split(":", 1)]
            else:
                parts = hdr.split(None, 1)
                k = parts[0] if parts else ""
                v = parts[1] if len(parts) > 1 else ""
            kl = k.lower()
            if kl == "title":
                title = v
            elif kl in ("author", "composer"):
                author = v
            elif kl in ("tempo", "bpm"):
                bpm = float(v)
            elif kl == "clef":
                clef = v.lower()
            elif kl == "patch":
                patch = int(v) if v.isdigit() else v
            elif kl == "step":
                step_beats = float(v)
            elif kl == "mode":
                forced_mode = v.lower()
            elif kl == "chip":
                if "2608" in v.lower():
                    chip = ChipType.YM2608
                elif "2612" in v.lower():
                    chip = ChipType.YM2612
            elif kl == "a4":
                a4_hz = float(v)
            continue

        m = _ROW_RE.match(line)
        if m:
            current_sys.append((m.group(1), m.group(2)))
        elif current_sys:
            systems.append(current_sys)
            current_sys = []

    if current_sys:
        systems.append(current_sys)

    if not systems:
        raise ValueError("No valid ASCII staff or tablature rows found (expected lines like 'E4|---o---|' or 'E|--0-2-3--|')")

    # Auto-detect tablature (digits present on lines) vs music staff (notehead markers o/q/h/w/x)
    all_bodies = "".join(body for sys_rows in systems for _, body in sys_rows)
    if forced_mode in ("tab", "tablature"):
        is_tab = True
    elif forced_mode == "staff":
        is_tab = False
    else:
        is_tab = any(ch.isdigit() for ch in all_bodies)

    if step_beats is None:
        step_beats = 0.5  # Each rhythmic column = eighth note by default

    events: list[NoteEvent] = []
    beat_offset = 0.0

    for sys_rows in systems:
        labels = [lbl for lbl, _ in sys_rows]
        bodies = [b for _, b in sys_rows]
        row_pitches = _resolve_row_pitches(labels, is_tab=is_tab, clef=clef)
        max_len = max(len(b) for b in bodies)
        padded = [b.ljust(max_len, "-") for b in bodies]

        # Identify rhythmic columns (ignore pure bar lines '|')
        # For tablature, group 2-digit fret numbers ('10'..'24') cleanly at their starting column
        col_notes: dict[int, list[tuple[int, float]]] = {}
        active_cols: list[int] = []

        if is_tab:
            for r_idx, row in enumerate(padded):
                c = 0
                while c < max_len:
                    if row[c].isdigit():
                        num_str = row[c]
                        if c + 1 < max_len and row[c + 1].isdigit():
                            num_str += row[c + 1]
                        fret = int(num_str)
                        midi = max(0, min(127, row_pitches[r_idx] + fret))
                        col_notes.setdefault(c, []).append((midi, 1.0))
                        c += len(num_str)
                    else:
                        c += 1
        else:
            for r_idx, row in enumerate(padded):
                c = 0
                while c < max_len:
                    ch = row[c]
                    if ch in _STAFF_HEAD_MULT:
                        acc = 0
                        if c > 0 and row[c - 1] in ("#", "+"):
                            acc = 1
                        elif c > 0 and row[c - 1] == "b":
                            acc = -1
                        midi = max(0, min(127, row_pitches[r_idx] + acc))
                        col_notes.setdefault(c, []).append((midi, _STAFF_HEAD_MULT[ch]))
                    c += 1

        # Map character column -> beat time: each non-bar character advances 0.5 * step_beats
        # so '--0--2--' (2 dashes per note) aligns cleanly to `step_beats` per note!
        # Even simpler: normalize spacing using column stride (2 chars = 1 step by default, or 1 char if dense)
        sorted_cols = sorted(col_notes.keys())
        if len(sorted_cols) >= 2:
            diffs = [b - a for a, b in zip(sorted_cols, sorted_cols[1:]) if b > a]
            # Filter out bar-line jumps by taking minimum positive diff
            min_stride = max(1, min(diffs))
            chars_per_step = 2 if min_stride >= 2 else 1
        else:
            chars_per_step = 2

        # Build column -> beat map ignoring '|' bar characters
        col_to_beat: list[float] = []
        non_bar = 0
        for c in range(max_len):
            is_bar = all(row[c] == "|" for row in padded)
            col_to_beat.append(beat_offset + (non_bar / float(chars_per_step)) * step_beats)
            if not is_bar:
                non_bar += 1

        for c_idx, c in enumerate(sorted_cols):
            start_b = col_to_beat[c]
            next_b = col_to_beat[sorted_cols[c_idx + 1]] if c_idx + 1 < len(sorted_cols) else (start_b + step_beats)
            for midi, mult in col_notes[c]:
                if is_tab:
                    dur_b = max(step_beats * 0.5, min(next_b - start_b, step_beats * 2.0))
                else:
                    dur_b = max(0.125, step_beats * mult)
                events.append(NoteEvent(start=start_b, duration=dur_b, pitch=midi, velocity=104))

        active_cols.extend(sorted_cols)
        sys_end_beat = beat_offset + (non_bar / float(chars_per_step)) * step_beats
        beat_offset = max(sys_end_beat, max((e.end for e in events), default=beat_offset))

    # Infer bass clef for bass tablature
    if is_tab and clef == "treble" and events and (sum(e.pitch for e in events) / len(events)) < 55:
        clef = "bass"
        if patch == 0:
            patch = "slap_bass"
    elif is_tab and patch == 0:
        patch = "guitar"

    trk = Track(
        name="Tab" if is_tab else "Staff",
        channel_kind=ChannelKind.FM,
        channel_index=0,
        patch=patch,
        clef=clef,
        events=events,
    )
    song = Song(
        title=title,
        author=author,
        chip=chip,
        a4_hz=a4_hz,
        tempo_changes=[TempoChange(0.0, bpm)],
        tracks=[trk],
    )
    song.sort_events()
    return song


def render_ascii_staff(song: Song, track_index: int = 0, step_beats: float = 0.5) -> str:
    """Render a pitched Track from a Song as a readable ASCII music staff."""
    if not song.tracks:
        return "(empty song)"
    trk = song.tracks[max(0, min(len(song.tracks) - 1, track_index))]
    is_bass = trk.clef == "bass"

    # Diatonic pitch rows from top to bottom (11 rows covering lines + spaces)
    if is_bass:
        rows = ["B3", "A3", "G3", "F3", "E3", "D3", "C3", "B2", "A2", "G2", "F2"]
        line_indices = {1, 3, 5, 7, 9}  # A3, F3, D3, B2, G2
    else:
        rows = ["G5", "F5", "E5", "D5", "C5", "B4", "A4", "G4", "F4", "E4", "D4"]
        line_indices = {1, 3, 5, 7, 9}  # F5, D5, B4, G4, E4

    row_steps = [midi_to_diatonic_step(parse_note_name(r))[0] for r in rows]
    total_steps = max(8, int(round(song.total_beats() / step_beats)) + 1)
    width = total_steps * 2

    grid = [
        [("-" if r in line_indices else " ") for _ in range(width)]
        for r in range(len(rows))
    ]

    for ev in trk.events:
        col = int(round(ev.start / step_beats)) * 2
        if not (0 <= col < width):
            continue
        step, acc = midi_to_diatonic_step(ev.pitch)
        # Clamp to closest displayed row
        best_r = min(range(len(rows)), key=lambda r: abs(row_steps[r] - step))
        head = "w" if ev.duration >= 3.5 else ("h" if ev.duration >= 1.75 else ("q" if ev.duration >= 0.85 else "e"))
        grid[best_r][col] = head
        if acc == 1 and col > 0:
            grid[best_r][col - 1] = "#"
        elif acc == -1 and col > 0:
            grid[best_r][col - 1] = "b"

    # Insert bar lines every 4 beats (8 steps = 16 chars)
    bar_stride = max(2, int(round(4.0 / step_beats)) * 2)
    out_lines = [
        f"# title: {song.title}",
        f"# tempo: {song.bpm_at(0.0):g}",
        f"# clef: {trk.clef}",
        f"# step: {step_beats:g}",
    ]
    for r, label in enumerate(rows):
        cells: list[str] = []
        for c in range(width):
            if c > 0 and c % bar_stride == 0:
                cells.append("|")
            cells.append(grid[r][c])
        out_lines.append(f"{label:<2}|{''.join(cells)}|")
    return "\n".join(out_lines) + "\n"
