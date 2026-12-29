"""Music theory, arbitrary-A4 tuning, and YM2612/YM2608 hardware pitch math."""

from __future__ import annotations

import math
import re

# Authentic hardware master clocks (Hz)
YM2612_CLOCK_NTSC: int = 7_670_454  # Sega Mega Drive / Genesis NTSC
YM2612_CLOCK_PAL: int = 7_600_489   # Sega Mega Drive PAL
YM2608_CLOCK: int = 7_987_200       # NEC PC-9801 OPNA

NOTE_NAMES_SHARP: tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
)
NOTE_NAMES_FLAT: tuple[str, ...] = (
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B",
)

# Semitone offsets from C within an octave (natural notes A..G properly spaced!)
NATURAL_SEMITONES: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

# Diatonic step index within an octave (C=0 .. B=6)
DIATONIC_STEPS: dict[str, int] = {
    "C": 0,
    "D": 1,
    "E": 2,
    "F": 3,
    "G": 4,
    "A": 5,
    "B": 6,
}

_NOTE_RE = re.compile(r"^\s*([A-Ga-g])\s*([#b+\-]{0,2})\s*(-?\d+)\s*$")

# Key signature accidentals: maps key name -> dict of step -> semitone alter (+1 / -1)
_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")

KEY_SIGNATURE_FIFTHS: dict[str, int] = {
    # Major keys
    "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
    "F": -1, "Bb": -2, "Eb": -3, "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7,
    # Minor keys
    "Am": 0, "Em": 1, "Bm": 2, "F#m": 3, "C#m": 4, "G#m": 5, "D#m": 6, "A#m": 7,
    "Dm": -1, "Gm": -2, "Cm": -3, "Fm": -4, "Bbm": -5, "Ebm": -6, "Abm": -7,
}


def key_signature_accidentals(key: str) -> dict[str, int]:
    """Return map of natural note letter ('A'..'G') -> semitone shift (+1 or -1)."""
    cleaned = key.strip()
    if not cleaned:
        return {}
    # Normalize capitalization, e.g. 'f#m' -> 'F#m', 'bb' -> 'Bb'
    norm = cleaned[0].upper() + cleaned[1:]
    norm = norm.replace("maj", "").replace("major", "").replace("min", "m").replace("minor", "m").strip()
    fifths = KEY_SIGNATURE_FIFTHS.get(norm, 0)
    if fifths > 0:
        return {note: 1 for note in _SHARP_ORDER[:fifths]}
    if fifths < 0:
        return {note: -1 for note in _FLAT_ORDER[:-fifths]}
    return {}


def fifths_to_key_name(fifths: int, mode: str = "major") -> str:
    """Convert MusicXML fifths (-7..7) and mode to a key signature name."""
    fifths = max(-7, min(7, fifths))
    is_minor = mode.lower().startswith("min")
    for name, val in KEY_SIGNATURE_FIFTHS.items():
        if val == fifths and name.endswith("m") == is_minor:
            return name
    return "Am" if is_minor else "C"


def parse_note_name(note: str) -> int:
    """Parse scientific pitch notation (e.g. 'C4', 'F#3', 'Bb5', 'C+4') into MIDI note number.

    C4 = 60, A4 = 69, C-1 = 0.
    """
    match = _NOTE_RE.match(note)
    if not match:
        raise ValueError(f"Invalid note name: {note!r}")
    letter, accidental, octave_str = match.groups()
    semitone = NATURAL_SEMITONES[letter.upper()]
    for ch in accidental:
        if ch in ("#", "+"):
            semitone += 1
        elif ch in ("b", "-"):
            semitone -= 1
    octave = int(octave_str)
    midi = (octave + 1) * 12 + semitone
    if not (0 <= midi <= 127):
        raise ValueError(f"Note {note!r} resolves to out-of-range MIDI {midi} (expected 0..127)")
    return midi


def midi_to_note_name(midi: int, prefer_flat: bool = False) -> str:
    """Convert MIDI note number (0..127) to scientific pitch name (C4 = 60, A4 = 69)."""
    if not (0 <= midi <= 127):
        raise ValueError(f"MIDI note out of range: {midi}")
    octave = (midi // 12) - 1
    names = NOTE_NAMES_FLAT if prefer_flat else NOTE_NAMES_SHARP
    return f"{names[midi % 12]}{octave}"


def midi_to_freq(midi: float, a4: float = 440.0) -> float:
    """Convert MIDI note number (may be fractional for detune/bend) to frequency in Hz."""
    if a4 <= 0:
        raise ValueError(f"Reference A4 frequency must be positive, got {a4}")
    return float(a4) * (2.0 ** ((float(midi) - 69.0) / 12.0))


def note_to_freq(note: str, a4: float = 440.0) -> float:
    """Convert note name (e.g. 'C4' -> 261.63 Hz at A4=440) to frequency in Hz."""
    return midi_to_freq(parse_note_name(note), a4=a4)


def freq_to_midi(freq: float, a4: float = 440.0) -> float:
    """Convert frequency in Hz to continuous MIDI note number."""
    if freq <= 0 or a4 <= 0:
        raise ValueError(f"Frequencies must be positive: freq={freq}, a4={a4}")
    return 69.0 + 12.0 * math.log2(freq / a4)


def freq_to_opn_fnum_block(
    freq: float,
    clock: int = YM2612_CLOCK_NTSC,
) -> tuple[int, int]:
    """Compute exact YM2612/YM2608 hardware (F-Number, Block) for a target frequency.

    Hardware relationship:
        f_note = (clock / 144) * fnum * 2^(block - 1) / 2^20
        fnum   = round(f_note * 144 * 2^(21 - block) / clock)

    Selects the lowest block in 0..7 that keeps fnum <= 2047, maximizing pitch
    resolution (typically fnum in 1024..2047 except at lowest block 0).
    """
    if freq <= 0:
        return (0, 0)
    fs = clock / 144.0
    # Start at block 0 and increment until fnum fits in 11 bits (<= 2047)
    for block in range(8):
        fnum = round(freq * (1 << (21 - block)) / fs)
        if fnum <= 2047:
            return (max(0, int(fnum)), block)
    return (2047, 7)


def opn_fnum_block_to_freq(
    fnum: int,
    block: int,
    clock: int = YM2612_CLOCK_NTSC,
) -> float:
    """Convert YM2612/YM2608 hardware (F-Number, Block) back to frequency in Hz."""
    if fnum <= 0:
        return 0.0
    fs = clock / 144.0
    return fs * fnum * (2.0 ** (block - 1)) / float(1 << 20)


def freq_to_ssg_period(freq: float, clock: int = YM2608_CLOCK) -> int:
    """Compute 12-bit YM2608 SSG (AY-3-8910) tone period for a frequency in Hz.

    YM2608 prescales master clock by 4 for SSG (7,987,200 / 4 = 1,996,800 Hz),
    and the tone square-wave period is 16 * TP SSG clocks -> clock / (64 * TP).
    """
    if freq <= 0:
        return 0
    period = round(clock / (64.0 * freq))
    return max(1, min(4095, int(period)))


def ssg_period_to_freq(period: int, clock: int = YM2608_CLOCK) -> float:
    """Convert 12-bit YM2608 SSG tone period back to frequency in Hz."""
    if period <= 0:
        return 0.0
    return clock / (64.0 * period)


def midi_to_diatonic_step(midi: int, prefer_flat: bool = False) -> tuple[int, int]:
    """Map MIDI note to (diatonic_step_from_C4, accidental) for music staff rendering.

    C4 -> (0, 0), C#4 -> (0, +1) [or Db4 -> (1, -1)], D4 -> (1, 0), ..., B4 -> (6, 0), C5 -> (7, 0).
    """
    octave = (midi // 12) - 1
    pc = midi % 12
    if prefer_flat:
        table = (
            (0, 0), (1, -1), (1, 0), (2, -1), (2, 0), (3, 0),
            (4, -1), (4, 0), (5, -1), (5, 0), (6, -1), (6, 0),
        )
    else:
        table = (
            (0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (3, 0),
            (3, 1), (4, 0), (4, 1), (5, 0), (5, 1), (6, 0),
        )
    step_in_oct, acc = table[pc]
    return ((octave - 4) * 7 + step_in_oct, acc)
