"""MML (Music Macro Language) parser and exporter for YM2612 & YM2608.

Supports multi-track FM / SSG / Rhythm / DAC MML:
- Headers: #title, #author, #chip (ym2612|ym2608), #a4, #tempo, #key, #notes
- Custom 4-op patches: @N = { alg=4 fb=5 | mul=1 dt=0 tl=20 ... | ... } or positional 38-46 numbers
- Track prefixes: A..F (FM1..FM6), G..I (SSG1..SSG3), R (YM2608 Rhythm), D (YM2612 DAC)
- Commands: c..b (+/#/-), r, n<midi>, {chord}, o<0-8>, >, <, l<len>, t<bpm>, v<0-15>, V<0-127>,
            @<patch>, p<0-3|L|R|C>, q<1-8>, Q<1-100>, D<cents>, _<transpose>, [..:..]N, L, M<0-3>, w<0-31>
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ym_music.patches import FMPatch, OperatorParams, PRESET_PATCHES
from ym_music.song import (
    ChannelKind,
    ChipType,
    NoteEvent,
    RhythmInstrument,
    Song,
    TempoChange,
    Track,
)
from ym_music.theory import NATURAL_SEMITONES, NOTE_NAMES_SHARP

# Standard drum single-letter symbols inside R (YM2608 Rhythm) and D (YM2612 DAC) tracks
_DRUM_CHAR_MAP: dict[str, int] = {
    "b": int(RhythmInstrument.BD),
    "k": int(RhythmInstrument.BD),
    "s": int(RhythmInstrument.SD),
    "c": int(RhythmInstrument.TOP),
    "h": int(RhythmInstrument.HH),
    "m": int(RhythmInstrument.TOM),
    "i": int(RhythmInstrument.RIM),
}

_TRACK_LABEL_RE = re.compile(
    r"^\s*(?:(FM[1-6]|SSG[1-3]|RHYTHM|DAC)|([A-IRDa-ird]+))\s+(.*)$"
)
_PATCH_DEF_START_RE = re.compile(r"^\s*@(\d+)\s*=\s*\{(.*)$")


def _strip_comments(line: str) -> str:
    for marker in ("//", ";"):
        idx = line.find(marker)
        if idx >= 0:
            line = line[:idx]
    return line


def _parse_patch_body(patch_id: int, body: str) -> FMPatch:
    """Parse either key=value operator blocks or positional numeric FM patch definitions."""
    text = body.strip()
    if "|" in text or "=" in text:
        parts = [p.strip() for p in text.split("|")]
        header_part = parts[0]
        op_parts = parts[1:]
        alg = 0
        fb = 0
        name = f"custom_{patch_id}"
        for m in re.finditer(r'(\w+)\s*=\s*(?:"([^"]*)"|([^\s,}]+))', header_part):
            k = m.group(1).lower()
            v = m.group(2) if m.group(2) is not None else m.group(3)
            if k in ("alg", "algorithm"):
                alg = int(v)
            elif k in ("fb", "feedback"):
                fb = int(v)
            elif k == "name":
                name = v
        ops: list[OperatorParams] = []
        for op_txt in op_parts[:4]:
            kv: dict[str, int] = {}
            for m in re.finditer(r"(\w+)\s*=\s*(-?\d+)", op_txt):
                kv[m.group(1).lower()] = int(m.group(2))
            ops.append(
                OperatorParams(
                    mul=kv.get("mul", 1),
                    dt=kv.get("dt", 0),
                    tl=kv.get("tl", 0),
                    rs=kv.get("rs", kv.get("ks", 0)),
                    ar=kv.get("ar", 31),
                    am=kv.get("am", 0),
                    d1r=kv.get("d1r", kv.get("dr", 0)),
                    d2r=kv.get("d2r", kv.get("sr", 0)),
                    sl=kv.get("sl", kv.get("d1l", 0)),
                    rr=kv.get("rr", 7),
                    ssg_eg=kv.get("ssg", kv.get("ssg_eg", 0)),
                )
            )
        while len(ops) < 4:
            ops.append(OperatorParams(tl=127))
        return FMPatch(
            name=name,
            algorithm=alg,
            feedback=fb,
            operators=(ops[0], ops[1], ops[2], ops[3]),
        )

    # Positional numeric format: ALG, FB, then 4 operators x (AR, D1R, D2R, RR, SL, TL, RS, MUL, DT)
    nums = [int(x) for x in re.findall(r"-?\d+", text)]
    if len(nums) < 38:
        raise ValueError(f"Custom patch @{patch_id} expects at least 38 integers (ALG, FB, 4x9 op params), got {len(nums)}")
    alg, fb = nums[0], nums[1]
    op_width = (len(nums) - 2) // 4
    ops = []
    for i in range(4):
        chunk = nums[2 + i * op_width : 2 + (i + 1) * op_width]
        ar, d1r, d2r, rr, sl, tl, rs, mul, dt = chunk[:9]
        am = chunk[9] if len(chunk) > 9 else 0
        ssg = chunk[10] if len(chunk) > 10 else 0
        ops.append(OperatorParams(mul=mul, dt=dt, tl=tl, rs=rs, ar=ar, am=am, d1r=d1r, d2r=d2r, sl=sl, rr=rr, ssg_eg=ssg))
    return FMPatch(name=f"custom_{patch_id}", algorithm=alg, feedback=fb, operators=(ops[0], ops[1], ops[2], ops[3]))


def _expand_loops(body: str) -> str:
    """Expand nested MML loops `[ ... : ... ]N` cleanly into linear command text."""
    # Parse balanced [...] brackets recursively
    def parse_segment(s: str, pos: int) -> tuple[str, int]:
        out: list[str] = []
        n = len(s)
        while pos < n:
            ch = s[pos]
            if ch == "[":
                # Find matching ]
                depth = 1
                j = pos + 1
                colon_idx = -1
                while j < n and depth > 0:
                    if s[j] == "[":
                        depth += 1
                    elif s[j] == "]":
                        depth -= 1
                    elif s[j] == ":" and depth == 1 and colon_idx < 0:
                        colon_idx = j
                    j += 1
                inner_end = j - 1 if depth == 0 else n
                # Read repeat count immediately after ']'
                k = j
                while k < n and s[k].isdigit():
                    k += 1
                count = int(s[j:k]) if k > j else 2
                count = max(1, min(64, count))
                if colon_idx >= 0:
                    head = _expand_loops(s[pos + 1 : colon_idx])
                    tail = _expand_loops(s[colon_idx + 1 : inner_end])
                    for rep in range(count):
                        out.append(head)
                        if rep < count - 1:
                            out.append(tail)
                else:
                    inner = _expand_loops(s[pos + 1 : inner_end])
                    out.append(inner * count)
                pos = k
            else:
                out.append(ch)
                pos += 1
        return ("".join(out), pos)

    expanded, _ = parse_segment(body, 0)
    return expanded


@dataclass
class _TrackParseState:
    channel_kind: ChannelKind
    channel_index: int
    name: str
    octave: int = 4
    default_length: float = 1.0  # In beats (l4 = 1.0 beat)
    velocity: int = 108
    gate: float = 0.875
    pan: int = 3
    detune_cents: float = 0.0
    transpose: int = 0
    patch: int | str = 0
    beat: float = 0.0
    ssg_tone: bool = True
    ssg_noise: bool = False
    ssg_noise_period: int | None = None
    events: list[NoteEvent] = field(default_factory=list)


def _track_id_to_spec(token: str) -> list[tuple[str, ChannelKind, int]]:
    up = token.upper()
    if up.startswith("FM") and len(up) == 3 and up[2] in "123456":
        idx = int(up[2]) - 1
        return [(f"FM{idx + 1}", ChannelKind.FM, idx)]
    if up.startswith("SSG") and len(up) == 4 and up[3] in "123":
        idx = int(up[3]) - 1
        return [(f"SSG{idx + 1}", ChannelKind.SSG, idx)]
    if up == "RHYTHM":
        return [("RHYTHM", ChannelKind.RHYTHM, 0)]
    if up == "DAC":
        return [("DAC", ChannelKind.DAC, 0)]

    specs: list[tuple[str, ChannelKind, int]] = []
    for ch in up:
        if "A" <= ch <= "F":
            idx = ord(ch) - ord("A")
            specs.append((f"FM{idx + 1}", ChannelKind.FM, idx))
        elif "G" <= ch <= "I":
            idx = ord(ch) - ord("G")
            specs.append((f"SSG{idx + 1}", ChannelKind.SSG, idx))
        elif ch == "R":
            specs.append(("RHYTHM", ChannelKind.RHYTHM, 0))
        elif ch == "D":
            specs.append(("DAC", ChannelKind.DAC, 0))
    return specs


def _read_int(s: str, pos: int, signed: bool = False) -> tuple[int | None, int]:
    n = len(s)
    start = pos
    if signed and pos < n and s[pos] in "+-":
        pos += 1
    digits_start = pos
    while pos < n and s[pos].isdigit():
        pos += 1
    if pos == digits_start:
        return (None, start)
    return (int(s[start:pos]), pos)


def _read_duration(s: str, pos: int, default_beats: float) -> tuple[float, int]:
    """Read optional MML length number (e.g. '8', '4.', '16..', '%48') -> beats."""
    n = len(s)
    base = default_beats
    if pos < n and s[pos] == "%":
        val, pos = _read_int(s, pos + 1)
        if val is not None and val > 0:
            base = val / 48.0  # 48 ticks per quarter note (standard MML)
    else:
        val, new_pos = _read_int(s, pos)
        if val is not None and val > 0:
            base = 4.0 / float(val)
            pos = new_pos
    # Dotted rhythms: each '.' adds half of previous increment
    add = base * 0.5
    while pos < n and s[pos] == ".":
        base += add
        add *= 0.5
        pos += 1
    return (base, pos)


def parse_mml(text: str, default_chip: ChipType | None = None, a4_hz: float | None = None) -> Song:
    """Parse an MML string into a multi-track Song."""
    title = "Untitled MML"
    author = ""
    notes_text = ""
    chip: ChipType | None = default_chip
    parsed_a4: float = 440.0
    default_bpm: float = 120.0
    key_sig = "C"
    custom_patches: dict[int, FMPatch] = {}

    raw_tracks: dict[str, tuple[ChannelKind, int, list[str]]] = {}
    lines = text.splitlines()
    idx = 0
    in_patch_id: int | None = None
    patch_buf: list[str] = []
    explicit_tracks_seen = False

    while idx < len(lines):
        raw_line = _strip_comments(lines[idx]).strip()
        idx += 1
        if not raw_line:
            continue

        # Continuation of a multiline @N = { ... } patch definition
        if in_patch_id is not None:
            close_i = raw_line.find("}")
            if close_i >= 0:
                patch_buf.append(raw_line[:close_i])
                custom_patches[in_patch_id] = _parse_patch_body(in_patch_id, "\n".join(patch_buf))
                in_patch_id = None
                patch_buf = []
            else:
                patch_buf.append(raw_line)
            continue

        # Header directives (#title, #chip, #a4, #tempo, #author, #key, #notes)
        if raw_line.startswith("#"):
            parts = raw_line[1:].strip().split(None, 1)
            if not parts:
                continue
            key = parts[0].lower()
            val = parts[1].strip() if len(parts) > 1 else ""
            if key == "title":
                title = val
            elif key in ("author", "composer"):
                author = val
            elif key == "chip":
                v_low = val.lower()
                if "2608" in v_low or "opna" in v_low:
                    chip = ChipType.YM2608
                elif "2612" in v_low or "opn2" in v_low:
                    chip = ChipType.YM2612
            elif key in ("a4", "tuning"):
                parsed_a4 = float(val)
            elif key in ("tempo", "bpm"):
                default_bpm = float(val)
            elif key == "key":
                key_sig = val
            elif key == "notes":
                notes_text = val
            continue

        # Custom patch definition @N = { ... }
        pm = _PATCH_DEF_START_RE.match(raw_line)
        if pm:
            pid = int(pm.group(1))
            rest = pm.group(2)
            close_i = rest.find("}")
            if close_i >= 0:
                custom_patches[pid] = _parse_patch_body(pid, rest[:close_i])
            else:
                in_patch_id = pid
                patch_buf = [rest]
            continue

        # Track-prefixed MML line (A..F, G..I, R, D, FM1..6, SSG1..3)
        tm = _TRACK_LABEL_RE.match(raw_line)
        if tm:
            label = tm.group(1) or tm.group(2)
            content = tm.group(3)
            specs = _track_id_to_spec(label)
            # Guard against treating normal note lines like "c d e f" as track label "C"
            # Treat single lowercase 'a'..'g' as notes unless uppercase or explicit FM/SSG/R/D
            is_ambiguous_single_lower = (
                tm.group(2) is not None
                and len(tm.group(2)) == 1
                and tm.group(2).islower()
                and tm.group(2) in "abcdefg"
                and not explicit_tracks_seen
            )
            if specs and not is_ambiguous_single_lower:
                explicit_tracks_seen = True
                for tname, kind, ch_idx in specs:
                    entry = raw_tracks.setdefault(tname, (kind, ch_idx, []))
                    entry[2].append(content)
                continue

        # Fallback: unprefixed MML goes to FM1
        entry = raw_tracks.setdefault("FM1", (ChannelKind.FM, 0, []))
        entry[2].append(raw_line)

    # Infer YM2608 automatically if SSG or Rhythm tracks are present and chip wasn't forced
    uses_2608_only = any(
        kind in (ChannelKind.SSG, ChannelKind.RHYTHM) for kind, _, _ in raw_tracks.values()
    )
    final_chip = chip if chip is not None else (ChipType.YM2608 if uses_2608_only else ChipType.YM2612)
    final_a4 = a4_hz if a4_hz is not None else parsed_a4

    tempo_changes: list[TempoChange] = [TempoChange(0.0, default_bpm)]
    loop_beat: float | None = None
    tracks: list[Track] = []

    for tname, (kind, ch_idx, chunks) in raw_tracks.items():
        body = _expand_loops(" ".join(chunks))
        st = _TrackParseState(channel_kind=kind, channel_index=ch_idx, name=tname)
        pos = 0
        n = len(body)
        tie_next = False

        while pos < n:
            ch = body[pos]
            if ch.isspace() or ch == "|":
                pos += 1
                continue

            # Tie operator
            if ch in ("&", "^"):
                tie_next = True
                pos += 1
                continue

            # Infinite loop marker
            if ch == "L":
                if loop_beat is None:
                    loop_beat = st.beat
                pos += 1
                continue

            # Octave shifts
            if ch == ">":
                st.octave = min(8, st.octave + 1)
                pos += 1
                continue
            if ch == "<":
                st.octave = max(0, st.octave - 1)
                pos += 1
                continue

            # Octave set
            if ch == "o":
                val, pos = _read_int(body, pos + 1)
                if val is not None:
                    st.octave = max(0, min(8, val))
                continue

            # Default note length
            if ch == "l":
                dur, pos = _read_duration(body, pos + 1, st.default_length)
                st.default_length = dur
                continue

            # Tempo change
            if ch == "t":
                val, pos = _read_int(body, pos + 1)
                if val is not None and val > 0:
                    # Replace existing tempo at exact same beat or append
                    tempo_changes = [tc for tc in tempo_changes if abs(tc.beat - st.beat) > 1e-6]
                    tempo_changes.append(TempoChange(st.beat, float(val)))
                continue

            # Volume (v0..15 or V0..127)
            if ch == "v":
                val, pos = _read_int(body, pos + 1)
                if val is not None:
                    st.velocity = max(0, min(127, round((max(0, min(15, val)) / 15.0) * 127.0)))
                continue
            if ch == "V":
                val, pos = _read_int(body, pos + 1)
                if val is not None:
                    st.velocity = max(0, min(127, val))
                continue

            # Gate / Quantize (q1..8 or Q1..100)
            if ch == "q":
                val, pos = _read_int(body, pos + 1)
                if val is not None:
                    st.gate = max(0.05, min(1.0, val / 8.0))
                continue
            if ch == "Q":
                val, pos = _read_int(body, pos + 1)
                if val is not None:
                    st.gate = max(0.05, min(1.0, val / 100.0))
                continue

            # Pan (p0..3 or pL/pR/pC)
            if ch == "p":
                pos += 1
                if pos < n and body[pos].upper() in ("L", "R", "C"):
                    pchar = body[pos].upper()
                    st.pan = 2 if pchar == "L" else (1 if pchar == "R" else 3)
                    pos += 1
                else:
                    val, pos = _read_int(body, pos)
                    if val is not None:
                        st.pan = max(0, min(3, val))
                continue

            # Patch change (@0..255 or @"name" or @name)
            if ch == "@":
                pos += 1
                if pos < n and body[pos] == '"':
                    end_q = body.find('"', pos + 1)
                    if end_q >= 0:
                        st.patch = body[pos + 1 : end_q]
                        pos = end_q + 1
                else:
                    val, new_pos = _read_int(body, pos)
                    if val is not None:
                        st.patch = val
                        pos = new_pos
                    else:
                        m_name = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", body[pos:])
                        if m_name:
                            st.patch = m_name.group(1)
                            pos += len(m_name.group(1))
                continue

            # Detune (D+12 / D-25 cents)
            if ch == "D":
                val, pos = _read_int(body, pos + 1, signed=True)
                if val is not None:
                    st.detune_cents = float(val)
                continue

            # Transpose (_+2 / _-3 / K+2)
            if ch in ("_", "K"):
                val, pos = _read_int(body, pos + 1, signed=True)
                if val is not None:
                    st.transpose = val
                continue

            # SSG mixer mode (M0..M3) & noise period (w0..31)
            if ch == "M":
                val, pos = _read_int(body, pos + 1)
                if val is not None:
                    st.ssg_tone = bool(val & 1)
                    st.ssg_noise = bool(val & 2)
                continue
            if ch == "w":
                val, pos = _read_int(body, pos + 1)
                if val is not None:
                    st.ssg_noise_period = max(0, min(31, val))
                continue

            # Rest
            if ch == "r":
                dur, pos = _read_duration(body, pos + 1, st.default_length)
                st.beat += dur
                tie_next = False
                continue

            # Rhythm / DAC drum hits (single drum letter or {bh} simultaneous hits)
            if kind in (ChannelKind.RHYTHM, ChannelKind.DAC):
                if ch == "{":
                    end_b = body.find("}", pos + 1)
                    if end_b < 0:
                        end_b = n
                    inner = body[pos + 1 : end_b].lower()
                    dur, pos = _read_duration(body, end_b + 1, st.default_length)
                    for dch in inner:
                        if dch in _DRUM_CHAR_MAP:
                            st.events.append(
                                NoteEvent(
                                    start=st.beat,
                                    duration=dur,
                                    pitch=_DRUM_CHAR_MAP[dch],
                                    velocity=st.velocity,
                                    pan=st.pan,
                                )
                            )
                    st.beat += dur
                    continue
                if ch.lower() in _DRUM_CHAR_MAP:
                    inst = _DRUM_CHAR_MAP[ch.lower()]
                    dur, pos = _read_duration(body, pos + 1, st.default_length)
                    st.events.append(
                        NoteEvent(
                            start=st.beat,
                            duration=dur,
                            pitch=inst,
                            velocity=st.velocity,
                            pan=st.pan,
                        )
                    )
                    st.beat += dur
                    continue

            # Chord {c e g}4
            if ch == "{":
                end_b = body.find("}", pos + 1)
                if end_b < 0:
                    end_b = n
                chord_str = body[pos + 1 : end_b]
                dur, pos = _read_duration(body, end_b + 1, st.default_length)
                local_oct = st.octave
                c_pos = 0
                while c_pos < len(chord_str):
                    cch = chord_str[c_pos]
                    if cch == ">":
                        local_oct = min(8, local_oct + 1)
                        c_pos += 1
                    elif cch == "<":
                        local_oct = max(0, local_oct - 1)
                        c_pos += 1
                    elif cch.lower() in "cdefgab":
                        semi = NATURAL_SEMITONES[cch.upper()]
                        c_pos += 1
                        while c_pos < len(chord_str) and chord_str[c_pos] in "+#-":
                            semi += 1 if chord_str[c_pos] in "+#" else -1
                            c_pos += 1
                        midi = max(0, min(127, (local_oct + 1) * 12 + semi + st.transpose))
                        st.events.append(
                            NoteEvent(
                                start=st.beat,
                                duration=dur,
                                pitch=midi,
                                velocity=st.velocity,
                                gate=st.gate,
                                pan=st.pan,
                                detune_cents=st.detune_cents,
                                patch=st.patch,
                                ssg_tone=st.ssg_tone,
                                ssg_noise=st.ssg_noise,
                                ssg_noise_period=st.ssg_noise_period,
                            )
                        )
                    else:
                        c_pos += 1
                st.beat += dur
                tie_next = False
                continue

            # Direct MIDI note n<num>
            if ch == "n":
                val, pos = _read_int(body, pos + 1)
                if val is not None:
                    dur, pos = _read_duration(body, pos, st.default_length)
                    midi = max(0, min(127, val + st.transpose))
                    st.events.append(
                        NoteEvent(
                            start=st.beat,
                            duration=dur,
                            pitch=midi,
                            velocity=st.velocity,
                            gate=st.gate,
                            pan=st.pan,
                            detune_cents=st.detune_cents,
                            patch=st.patch,
                            tie_from_prev=tie_next,
                            ssg_tone=st.ssg_tone,
                            ssg_noise=st.ssg_noise,
                            ssg_noise_period=st.ssg_noise_period,
                        )
                    )
                    st.beat += dur
                    tie_next = False
                continue

            # Pitched note c..b
            if ch.lower() in "cdefgab":
                semi = NATURAL_SEMITONES[ch.upper()]
                pos += 1
                while pos < n and body[pos] in "+#-":
                    semi += 1 if body[pos] in "+#" else -1
                    pos += 1
                dur, pos = _read_duration(body, pos, st.default_length)
                midi = max(0, min(127, (st.octave + 1) * 12 + semi + st.transpose))
                if tie_next and st.events and st.events[-1].pitch == midi:
                    # Merge tied note duration seamlessly
                    st.events[-1].duration += dur
                else:
                    st.events.append(
                        NoteEvent(
                            start=st.beat,
                            duration=dur,
                            pitch=midi,
                            velocity=st.velocity,
                            gate=st.gate,
                            pan=st.pan,
                            detune_cents=st.detune_cents,
                            patch=st.patch,
                            tie_from_prev=tie_next,
                            ssg_tone=st.ssg_tone,
                            ssg_noise=st.ssg_noise,
                            ssg_noise_period=st.ssg_noise_period,
                        )
                    )
                st.beat += dur
                tie_next = False
                continue

            # Unknown token: skip gracefully
            pos += 1

        initial_patch = st.events[0].patch if (st.events and st.events[0].patch is not None) else st.patch
        clef = "percussion" if kind in (ChannelKind.RHYTHM, ChannelKind.DAC) else (
            "bass" if (st.events and sum(e.pitch for e in st.events) / len(st.events) < 57) else "treble"
        )
        tracks.append(
            Track(
                name=st.name,
                channel_kind=kind,
                channel_index=ch_idx,
                patch=initial_patch,
                pan=st.pan,
                clef=clef,
                events=st.events,
            )
        )

    song = Song(
        title=title,
        author=author,
        notes_text=notes_text,
        chip=final_chip,
        a4_hz=final_a4,
        tempo_changes=tempo_changes,
        key_signature=key_sig,
        tracks=tracks,
        custom_patches=custom_patches,
        loop_beat=loop_beat,
    )
    song.sort_events()
    return song


def _beats_to_mml_len(beats: float) -> str:
    """Convert beat duration into clean MML length token (e.g. '4', '8.', '2', or '%ticks')."""
    candidates = [
        (4.0, "1"), (3.0, "2."), (2.0, "2"), (1.5, "4."), (1.0, "4"),
        (0.75, "8."), (0.5, "8"), (0.375, "16."), (0.25, "16"), (0.125, "32"), (0.0625, "64"),
    ]
    for val, tok in candidates:
        if abs(beats - val) <= 0.025:
            return tok
    ticks = max(1, round(beats * 48.0))
    return f"%{ticks}"


def song_to_mml(song: Song) -> str:
    """Export a Song to clean, readable, round-trippable MML text."""
    lines: list[str] = [
        f"#title {song.title}",
    ]
    if song.author:
        lines.append(f"#author {song.author}")
    lines.append(f"#chip {song.chip.value}")
    lines.append(f"#a4 {song.a4_hz:g}")
    lines.append(f"#tempo {song.bpm_at(0.0):g}")
    if song.key_signature:
        lines.append(f"#key {song.key_signature}")
    lines.append("")

    # Emit custom patch definitions
    for pid, patch in sorted(song.custom_patches.items()):
        op_strs = [
            f"mul={o.mul} dt={o.dt} tl={o.tl} rs={o.rs} ar={o.ar} d1r={o.d1r} d2r={o.d2r} sl={o.sl} rr={o.rr}"
            for o in patch.operators
        ]
        lines.append(f'@{pid} = {{ alg={patch.algorithm} fb={patch.feedback} name="{patch.name}" | ' + " | ".join(op_strs) + " }")
    if song.custom_patches:
        lines.append("")

    drum_letters = ("b", "s", "c", "h", "m", "i")

    for trk in song.tracks:
        if trk.channel_kind == ChannelKind.FM:
            prefix = chr(ord("A") + max(0, min(5, trk.channel_index)))
        elif trk.channel_kind == ChannelKind.SSG:
            prefix = chr(ord("G") + max(0, min(2, trk.channel_index)))
        elif trk.channel_kind == ChannelKind.RHYTHM:
            prefix = "R"
        else:
            prefix = "D"

        tokens: list[str] = []
        if trk.channel_kind == ChannelKind.FM:
            p_ref = trk.patch
            if isinstance(p_ref, int):
                tokens.append(f"@{p_ref}")
            else:
                # Prefer numeric index for preset names if available
                idx_match = next((i for i, p in enumerate(PRESET_PATCHES) if p.name == p_ref), None)
                tokens.append(f"@{idx_match}" if idx_match is not None else f'@"{p_ref}"')

        cur_beat = 0.0
        cur_oct = 4
        tokens.append("o4")
        tokens.append("l4")

        for ev in sorted(trk.events, key=lambda e: e.start):
            gap = ev.start - cur_beat
            if gap > 0.02:
                tokens.append(f"r{_beats_to_mml_len(gap)}")
                cur_beat = ev.start

            len_tok = _beats_to_mml_len(ev.duration)
            if trk.channel_kind in (ChannelKind.RHYTHM, ChannelKind.DAC):
                tokens.append(f"{drum_letters[ev.pitch % 6]}{len_tok}")
            else:
                octv = (ev.pitch // 12) - 1
                if octv != cur_oct:
                    tokens.append(f"o{octv}")
                    cur_oct = octv
                name = NOTE_NAMES_SHARP[ev.pitch % 12].lower().replace("#", "+")
                tokens.append(f"{name}{len_tok}")
            cur_beat = max(cur_beat, ev.end)

        lines.append(f"{prefix} " + " ".join(tokens))

    return "\n".join(lines) + "\n"
