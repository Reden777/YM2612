"""Tests for music theory, A4 tuning, and YM2612/YM2608 hardware frequency conversion."""

import math
import pytest

from ym_music.theory import (
    YM2608_CLOCK,
    YM2612_CLOCK_NTSC,
    freq_to_midi,
    freq_to_opn_fnum_block,
    freq_to_ssg_period,
    key_signature_accidentals,
    midi_to_diatonic_step,
    midi_to_freq,
    midi_to_note_name,
    note_to_freq,
    opn_fnum_block_to_freq,
    parse_note_name,
    ssg_period_to_freq,
)


def test_c4_not_transposed_major_sixth() -> None:
    """Guard against legacy 2fm/3fm/4_639/speaker missing -9 semitone bug."""
    c4 = note_to_freq("C4", a4=440.0)
    a4 = note_to_freq("A4", a4=440.0)
    assert math.isclose(c4, 261.6255653, rel_tol=1e-5)
    assert math.isclose(a4, 440.0, rel_tol=1e-9)
    # C4 must be 9 semitones below A4, never 440 Hz!
    assert abs(c4 - 440.0) > 170.0


@pytest.mark.parametrize("a4_hz", [440.0, 444.0, 639.0, 432.0])
def test_custom_a4_tuning(a4_hz: float) -> None:
    """Arbitrary tuning (--a4) cleanly replaces duplicated 2fm/3fm/4_639 scripts."""
    assert math.isclose(note_to_freq("A4", a4=a4_hz), a4_hz, rel_tol=1e-9)
    assert math.isclose(note_to_freq("A5", a4=a4_hz), a4_hz * 2.0, rel_tol=1e-9)
    assert math.isclose(note_to_freq("C4", a4=a4_hz), a4_hz * (2.0 ** (-9.0 / 12.0)), rel_tol=1e-9)


def test_natural_notes_proper_diatonic_intervals() -> None:
    """Guard against legacy ym2612_simulator.py A-G chromatic semitone mapping bug."""
    midis = [parse_note_name(f"{n}4") for n in ("C", "D", "E", "F", "G", "A", "B")]
    assert midis == [60, 62, 64, 65, 67, 69, 71]
    assert parse_note_name("C#4") == parse_note_name("Db4") == 61
    assert parse_note_name("C+4") == 61
    assert midi_to_note_name(60) == "C4"
    assert midi_to_note_name(69) == "A4"
    assert math.isclose(freq_to_midi(midi_to_freq(64)), 64.0, abs_tol=1e-9)


@pytest.mark.parametrize("clock", [YM2612_CLOCK_NTSC, YM2608_CLOCK])
def test_opn_fnum_block_pitch_accuracy(clock: int) -> None:
    """Hardware F-Number & Block must stay in bit bounds and match target pitch within 0.15%."""
    for midi in range(24, 108):  # C1 .. B7
        target = midi_to_freq(midi, a4=440.0)
        fnum, block = freq_to_opn_fnum_block(target, clock=clock)
        assert 0 <= fnum <= 2047
        assert 0 <= block <= 7
        actual = opn_fnum_block_to_freq(fnum, block, clock=clock)
        rel_err = abs(actual - target) / target
        assert rel_err < 0.0015, f"MIDI {midi} ({target:.2f}Hz) -> ({fnum},{block}) = {actual:.2f}Hz"


def test_ym2608_ssg_period_accuracy() -> None:
    """12-bit YM2608 SSG tone period matches target frequency across C2..C7."""
    for midi in range(36, 97):
        target = midi_to_freq(midi, a4=440.0)
        tp = freq_to_ssg_period(target, clock=YM2608_CLOCK)
        assert 1 <= tp <= 4095
        actual = ssg_period_to_freq(tp, clock=YM2608_CLOCK)
        assert abs(actual - target) / target < 0.015


def test_key_signature_and_diatonic_steps() -> None:
    assert key_signature_accidentals("G") == {"F": 1}
    assert key_signature_accidentals("Dm") == {"B": -1}
    assert midi_to_diatonic_step(60) == (0, 0)   # C4
    assert midi_to_diatonic_step(61) == (0, 1)   # C#4
    assert midi_to_diatonic_step(61, prefer_flat=True) == (1, -1)  # Db4
    assert midi_to_diatonic_step(72) == (7, 0)   # C5
