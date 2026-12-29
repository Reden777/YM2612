"""Tests for continuous real-time synthesis streaming and safe WAV rendering."""

import wave
from pathlib import Path

import numpy as np

from ym_music.audio import RealtimeSynth
from ym_music.renderer import render_song, write_wav
from ym_music.song import ChannelKind, ChipType, NoteEvent, Song, Track


def test_realtime_synth_continuous_phase_no_screech() -> None:
    """Guard against legacy speaker.py bugs: continuous phase & smooth waveform across blocks!"""
    synth = RealtimeSynth(chip=ChipType.YM2612, sample_rate=44100, blocksize=512, a4_hz=440.0, patch="sine")
    synth.note_on(69, velocity=120)  # A4 = 440 Hz

    # Render 16 consecutive 512-sample blocks (equivalent to ~185 ms real-time stream)
    blocks = [synth.render_block(512) for _ in range(16)]
    stream = np.concatenate(blocks, axis=0)
    assert stream.dtype == np.float32
    assert stream.shape == (16 * 512, 2)

    # Check sample-to-sample derivative across EVERY block boundary (512, 1024, ...)
    # A 440 Hz sine wave has max step 2*pi*440/44100 * peak ≈ 0.063 * peak.
    # If phase reset at block boundaries (legacy speaker.py bug!), boundary jumps would be huge!
    mono = stream[:, 0]
    peak = float(np.max(np.abs(mono)))
    assert peak > 0.05
    diffs = np.abs(np.diff(mono))
    # Skip sample 0 attack click; check all internal block boundaries from block 2 onward
    for b_idx in range(2, 16):
        boundary = b_idx * 512
        boundary_jump = float(diffs[boundary - 1])
        assert boundary_jump < peak * 0.15, f"Phase discontinuity at block {b_idx}: jump={boundary_jump}"

    # Verify FFT peak is clean 440 Hz (not 60 Hz buzz!)
    steady = mono[1024:].astype(np.float64)
    spec = np.abs(np.fft.rfft(steady * np.hanning(len(steady))))
    freqs = np.fft.rfftfreq(len(steady), d=1.0 / 44100)
    peak_hz = float(freqs[int(np.argmax(spec[1:]) + 1)])
    assert abs(peak_hz - 440.0) < 8.0


def test_realtime_polyphony_and_recording() -> None:
    """Polyphonic chords + voice stealing + live recording convert cleanly to a Song."""
    synth = RealtimeSynth(chip=ChipType.YM2612, sample_rate=44100, patch="e_piano")
    synth.start_recording()
    for midi in (60, 64, 67, 72):
        synth.note_on(midi, velocity=100)
    buf = synth.render_block(1024)
    assert float(np.max(np.abs(buf))) > 0.05
    for midi in (60, 64, 67, 72):
        synth.note_off(midi)
    notes = synth.stop_recording()
    assert len(notes) == 4
    song = synth.recorded_to_song(bpm=120.0)
    total_evs = sum(len(t.events) for t in song.tracks)
    assert total_evs == 4


def test_write_wav_edge_cases(tmp_path: Path) -> None:
    """Guard against legacy 2fm.py buffer overshoot, release==0 crash, and silent divide-by-zero."""
    # 1. Silent buffer -> must not produce NaN or divide by zero
    silent_path = tmp_path / "silent.wav"
    write_wav(silent_path, np.zeros((1024, 2), dtype=np.float32), sample_rate=44100)
    with wave.open(str(silent_path), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getnframes() == 1024

    # 2. Rapid ultra-short tapped notes (duration 0.005 beats ~ 2.5 ms!)
    song = Song(
        title="FastTap",
        tracks=[
            Track(
                name="FM1",
                channel_kind=ChannelKind.FM,
                channel_index=0,
                events=[
                    NoteEvent(start=0.0, duration=0.005, pitch=60),
                    NoteEvent(start=0.01, duration=0.005, pitch=64),
                    NoteEvent(start=0.02, duration=0.005, pitch=67),
                ],
            )
        ],
    )
    audio = render_song(song, sample_rate=44100, tail_seconds=0.1)
    assert np.all(np.isfinite(audio))
    wav_path = tmp_path / "tap.wav"
    write_wav(wav_path, audio, sample_rate=44100)
    assert wav_path.stat().st_size > 44
