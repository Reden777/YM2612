"""Tests for VGM / VGZ binary compliance, GD3 tags, loops, and end-to-end FFT pitch accuracy."""

import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

from ym_music.mml import parse_mml
from ym_music.renderer import render_song, render_vgm
from ym_music.song import ChannelKind, ChipType, NoteEvent, Song, TempoChange, Track
from ym_music.theory import YM2608_CLOCK, YM2612_CLOCK_NTSC, note_to_freq, parse_note_name
from ym_music.vgm import VGM_VERSION_161, export_vgm, load_vgm, parse_vgm


def _fft_peak(mono: np.ndarray, sr: int = 44100) -> float:
    w = np.hanning(len(mono))
    spec = np.abs(np.fft.rfft(mono * w))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    return float(freqs[int(np.argmax(spec[1:]) + 1)])


def test_vgm_header_spec_ym2612_and_vgz(tmp_path: Path) -> None:
    song = parse_mml(
        """
        #title Test Mega Drive
        #author Tester
        #chip ym2612
        #tempo 120
        A @15 o4 l4 L c e g > c
        DAC l4 b s b s
        """
    )
    vgm_path = tmp_path / "out.vgm"
    vgz_path = tmp_path / "out.vgz"
    raw = export_vgm(song, path=vgm_path)
    gz = export_vgm(song, path=vgz_path)

    # Verify VGM binary header offsets strictly per VGM v1.61 specification
    assert raw[0:4] == b"Vgm "
    eof_rel = struct.unpack_from("<I", raw, 0x04)[0]
    assert eof_rel == len(raw) - 0x04
    assert struct.unpack_from("<I", raw, 0x08)[0] == VGM_VERSION_161
    assert struct.unpack_from("<I", raw, 0x2C)[0] == YM2612_CLOCK_NTSC
    assert struct.unpack_from("<I", raw, 0x48)[0] == 0
    assert struct.unpack_from("<I", raw, 0x34)[0] == 0xCC  # Data starts at 0x100
    assert struct.unpack_from("<I", raw, 0x1C)[0] > 0      # Loop offset set
    assert struct.unpack_from("<I", raw, 0x20)[0] > 0      # Loop samples set

    # Verify VGZ is valid gzip of identical VGM bytes
    assert gz[:2] == b"\x1f\x8b"
    assert gzip.decompress(gz) == raw

    # Verify parsed VGM + GD3 + PCM bank
    parsed = load_vgm(vgz_path)
    assert parsed.ym2612_clock == YM2612_CLOCK_NTSC
    assert parsed.ym2608_clock == 0
    assert len(parsed.pcm_bank) > 0
    assert parsed.loop_command_index is not None
    assert parsed.gd3 is not None
    assert parsed.gd3.track_name_en == "Test Mega Drive"
    assert parsed.gd3.author_en == "Tester"
    assert "Mega Drive" in parsed.gd3.system_name_en

    # Render 1 loop vs 2 loops -> 2 loops must be substantially longer
    a1 = render_vgm(parsed, loops=1)
    a2 = render_vgm(parsed, loops=2)
    assert len(a2) > int(len(a1) * 1.7)


def test_vgm_header_spec_ym2608() -> None:
    song = parse_mml(
        """
        #title PC98 Test
        #chip ym2608
        #tempo 120
        A @0 o4 l4 c d e f
        G o5 l8 c e g > c
        R l4 b s h c
        """
    )
    raw = export_vgm(song)
    assert struct.unpack_from("<I", raw, 0x2C)[0] == 0
    assert struct.unpack_from("<I", raw, 0x48)[0] == YM2608_CLOCK
    parsed = parse_vgm(raw)
    assert parsed.ym2608_clock == YM2608_CLOCK
    # Must contain 0x29 = 0x80 6-channel unlock command
    assert any(c.kind == "ym2608" and c.port == 0 and c.reg == 0x29 and (c.val & 0x80) for c in parsed.commands)
    audio = render_vgm(parsed)
    assert audio.shape[1] == 2
    assert float(np.max(np.abs(audio))) > 0.1


@pytest.mark.parametrize("chip", [ChipType.YM2612, ChipType.YM2608])
@pytest.mark.parametrize("note,a4", [("C4", 440.0), ("A4", 440.0), ("A4", 444.0), ("C4", 639.0)])
def test_end_to_end_pitch_accuracy_via_fft(chip: ChipType, note: str, a4: float) -> None:
    """Song -> VGM -> Chip -> Audio FFT peak must match exact target frequency for any A4."""
    song = Song(
        title="PitchCheck",
        chip=chip,
        a4_hz=a4,
        tempo_changes=[TempoChange(0.0, 120.0)],
        tracks=[
            Track(
                name="FM1",
                channel_kind=ChannelKind.FM,
                channel_index=0,
                patch="sine",
                events=[NoteEvent(start=0.0, duration=2.0, pitch=parse_note_name(note), velocity=127, gate=0.95)],
            )
        ],
    )
    audio = render_song(song, sample_rate=44100, tail_seconds=0.05)
    # Inspect middle steady-state slice
    mid = audio[4410 : 4410 + 16384, 0].astype(np.float64)
    measured = _fft_peak(mid, 44100)
    expected = note_to_freq(note, a4=a4)
    assert abs(measured - expected) < 3.5, f"{chip.value} {note} @ A4={a4}: got {measured:.2f} Hz, expected {expected:.2f} Hz"
