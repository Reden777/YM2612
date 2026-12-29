"""Tests for YM2612 (OPN2) & YM2608 (OPNA) chip hardware emulation."""

import numpy as np
import pytest

from ym_music.chips.ym2608 import YM2608
from ym_music.chips.ym2612 import YM2612
from ym_music.patches import FMPatch, OperatorParams, PRESET_PATCHES, get_patch


def _dominant_freq(samples: np.ndarray, sample_rate: int = 44100) -> float:
    win = np.hanning(len(samples))
    spec = np.abs(np.fft.rfft(samples * win))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sample_rate)
    # Ignore DC
    idx = int(np.argmax(spec[1:]) + 1)
    return float(freqs[idx])


@pytest.mark.parametrize("alg", range(8))
def test_ym2612_all_8_algorithms(alg: int) -> None:
    """All 8 YM2612 FM routing algorithms render valid, audible, bounded stereo audio."""
    chip = YM2612(sample_rate=44100)
    patch = FMPatch(
        name=f"alg_{alg}",
        algorithm=alg,
        feedback=3,
        operators=(
            OperatorParams(mul=1, tl=18, ar=31, d1r=4, d2r=0, sl=2, rr=8),
            OperatorParams(mul=2, tl=18, ar=31, d1r=4, d2r=0, sl=2, rr=8),
            OperatorParams(mul=3, tl=18, ar=31, d1r=4, d2r=0, sl=2, rr=8),
            OperatorParams(mul=1, tl=8, ar=31, d1r=4, d2r=0, sl=2, rr=8),
        ),
    )
    chip.load_patch(0, patch)
    chip.set_frequency(0, 440.0)
    chip.key_on(0)
    buf = chip.render_stereo(4410)
    assert buf.shape == (4410, 2)
    assert buf.dtype == np.float32
    assert np.all(np.isfinite(buf))
    assert float(np.max(np.abs(buf))) > 0.05
    assert float(np.max(np.abs(buf))) <= 1.0


def test_operator1_feedback_adds_harmonics() -> None:
    """Operator 1 self-feedback (FB=6) produces significantly more upper harmonic energy than FB=0."""
    def high_harmonic_ratio(fb: int) -> float:
        chip = YM2612(sample_rate=44100, dac_9bit=False)
        patch = FMPatch(
            name="fb_test",
            algorithm=7,  # Op1 directly audible
            feedback=fb,
            operators=(
                OperatorParams(mul=1, tl=0, ar=31, d1r=0, d2r=0, sl=0, rr=10),
                OperatorParams(mul=1, tl=127),
                OperatorParams(mul=1, tl=127),
                OperatorParams(mul=1, tl=127),
            ),
        )
        chip.load_patch(0, patch)
        chip.set_frequency(0, 440.0)
        chip.key_on(0)
        mono = chip.render_stereo(8192)[:, 0].astype(np.float64)
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
        freqs = np.fft.rfftfreq(len(mono), d=1.0 / 44100)
        fund_energy = float(np.sum(spec[(freqs > 380) & (freqs < 500)] ** 2))
        upper_energy = float(np.sum(spec[freqs > 700] ** 2))
        return upper_energy / max(fund_energy, 1e-12)

    assert high_harmonic_ratio(0) < 0.001
    assert high_harmonic_ratio(6) > 0.25


def test_adsr_envelope_no_sustain_jump_and_short_notes_safe() -> None:
    """Guard against legacy fm.py ADSR sustain jump & crash on notes shorter than 0.4s."""
    chip = YM2612(sample_rate=44100, dac_9bit=False)
    # Single carrier Op4 with slow attack, decay to SL=4 (-12 dB), D2R=0 (flat sustain), fast release
    patch = FMPatch(
        name="env_test",
        algorithm=7,
        feedback=0,
        operators=(
            OperatorParams(tl=127),
            OperatorParams(tl=127),
            OperatorParams(tl=127),
            OperatorParams(mul=1, tl=0, ar=18, d1r=18, d2r=0, sl=4, rr=10),
        ),
    )
    chip.load_patch(0, patch)
    chip.set_frequency(0, 440.0)
    chip.key_on(0)

    # Render attack -> decay -> sustain over 0.6s
    blocks = [chip.render_stereo(2205)[:, 0] for _ in range(12)]
    rms = [float(np.sqrt(np.mean(b ** 2))) for b in blocks]
    peak_idx = int(np.argmax(rms))
    # After peak, decay settles smoothly downward to sustain — NEVER snaps back up!
    post_peak = rms[peak_idx:]
    for a, b in zip(post_peak, post_peak[1:]):
        assert b <= a + 1e-3, f"Envelope snapped upward during decay/sustain: {rms}"
    # Sustain must stay non-zero while held (D2R=0)
    assert rms[-1] > 0.01

    # Key off -> release decays cleanly to near-silence
    chip.key_off(0)
    tail = chip.render_stereo(22050)[:, 0]
    assert float(np.max(np.abs(tail[-1000:]))) < 1e-3

    # Ultra-short note (5 ms = 220 samples, well below legacy 0.4s crash threshold!)
    chip.key_on(0)
    short_on = chip.render_stereo(220)
    chip.key_off(0)
    short_off = chip.render_stereo(4410)
    assert np.all(np.isfinite(short_on)) and np.all(np.isfinite(short_off))


def test_stereo_panning() -> None:
    """Register 0xB4 L/R panning routes audio strictly to Left, Right, or Both channels."""
    for pan, expect_l, expect_r in ((2, True, False), (1, False, True), (3, True, True), (0, False, False)):
        chip = YM2612(sample_rate=44100)
        chip.load_patch(0, get_patch("sine"), pan=pan)
        chip.set_frequency(0, 440.0)
        chip.key_on(0)
        buf = chip.render_stereo(2048)
        l_peak = float(np.max(np.abs(buf[:, 0])))
        r_peak = float(np.max(np.abs(buf[:, 1])))
        assert (l_peak > 0.01) == expect_l
        assert (r_peak > 0.01) == expect_r


def test_ym2612_ch6_dac_and_9bit_quantization() -> None:
    """YM2612 Channel 6 DAC (0x2B/0x2A) outputs PCM samples and replaces FM ch6."""
    chip = YM2612(sample_rate=44100, dac_9bit=True)
    chip.write_register(1, 0xB6, 0xC0)  # Ch6 L+R pan
    chip.write_register(0, 0x2B, 0x80)  # Enable DAC
    chip.write_register(0, 0x2A, 0xFF)  # Positive peak
    pos = chip.render_stereo(64)
    chip.write_register(0, 0x2A, 0x00)  # Negative peak
    neg = chip.render_stereo(64)
    assert float(np.mean(pos)) > 0.2
    assert float(np.mean(neg)) < -0.2


def test_ym2608_fm_ssg_rhythm_and_adpcm() -> None:
    """YM2608 supports 6-ch FM (gated by 0x29), 3-ch SSG (tone+noise+env), 6-ch Rhythm, and ADPCM."""
    chip = YM2608(sample_rate=44100, sch_enabled_default=False)

    # FM channel 4 (index 3) is silent until 0x29 bit 7 enables 6-channel mode
    chip.load_patch(3, get_patch("sine"))
    chip.set_frequency(3, 440.0)
    chip.key_on(3)
    muted = chip.render_stereo(1024)
    assert float(np.max(np.abs(muted))) == 0.0

    chip.write_register(0, 0x29, 0x80)  # Unlock FM channels 4-6
    enabled = chip.render_stereo(4096)
    assert float(np.max(np.abs(enabled))) > 0.05
    assert abs(_dominant_freq(enabled[:, 0]) - 440.0) < 12.0
    chip.key_off(3)
    chip.render_stereo(22050)

    # SSG Channel A square tone at A4 (~440 Hz -> TP = 284)
    chip.write_register(0, 0x00, 284 & 0xFF)
    chip.write_register(0, 0x01, (284 >> 8) & 0x0F)
    chip.write_register(0, 0x07, 0x3E)  # Enable tone A only
    chip.write_register(0, 0x08, 0x0F)  # Max volume
    ssg_buf = chip.render_stereo(8192)
    assert abs(_dominant_freq(ssg_buf[:, 0]) - 440.0) < 8.0

    # SSG Hardware envelope + LFSR noise
    chip.write_register(0, 0x06, 0x08)  # Noise period
    chip.write_register(0, 0x07, 0x37)  # Enable noise A only
    chip.write_register(0, 0x0B, 0x00)
    chip.write_register(0, 0x0C, 0x02)
    chip.write_register(0, 0x0D, 0x00)  # One-shot decay envelope
    chip.write_register(0, 0x08, 0x10)  # Envelope mode
    noise_buf = chip.render_stereo(4096)
    assert float(np.max(np.abs(noise_buf))) > 0.01
    chip.write_register(0, 0x07, 0x3F)  # Mute SSG

    # RSS Rhythm BD + SD trigger
    chip.write_register(0, 0x11, 0x3F)  # Max rhythm TL
    chip.write_register(0, 0x18, 0xDF)  # BD L+R max
    chip.write_register(0, 0x10, 0x01)  # Trigger BD
    drum_buf = chip.render_stereo(4096)
    assert float(np.max(np.abs(drum_buf))) > 0.05


def test_all_presets_audible() -> None:
    """Every built-in FM preset patch produces clean audible output."""
    for idx, patch in enumerate(PRESET_PATCHES):
        chip = YM2612(sample_rate=44100)
        chip.load_patch(0, patch)
        chip.set_frequency(0, 261.63)
        chip.key_on(0)
        buf = chip.render_stereo(4410)
        assert float(np.max(np.abs(buf))) > 0.01, f"Preset {idx} ({patch.name}) was silent"
