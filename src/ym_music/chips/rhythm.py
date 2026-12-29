"""YM2608 RSS (Rhythm Sound Source) 6-channel percussion synthesizer.

Matches YM2608 Port 0 registers:
- 0x10: Key On / Dump (bit 7 = dump, bits 0..5 = BD, SD, TOP, HH, TOM, RIM)
- 0x11: Rhythm Total Level (bits 0..5: 0..63, 63 = max)
- 0x18..0x1D: Per-instrument Pan (bit 7=L, bit 6=R) & Level (bits 0..4: 0..31, 31 = max)
"""

from __future__ import annotations

import numpy as np


def _build_drum_samples(sample_rate: int) -> tuple[np.ndarray, ...]:
    """Synthesize deterministic PC-98 / YM2608-inspired 12-bit quantized percussion waveforms."""
    rng = np.random.default_rng(2608)

    def quantize_12bit(x: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(x))) if len(x) else 1.0
        if peak > 0:
            x = x / peak
        return np.round(x * 2047.0) / 2047.0

    # 0: Bass Drum (BD) - punchy pitch-swept sine + click transient
    n_bd = int(sample_rate * 0.22)
    t = np.arange(n_bd, dtype=np.float64) / sample_rate
    freq_bd = 48.0 + 135.0 * np.exp(-t * 38.0)
    phase_bd = 2.0 * np.pi * np.cumsum(freq_bd) / sample_rate
    bd = np.sin(phase_bd) * np.exp(-t * 14.0) + 0.35 * np.sin(2.0 * np.pi * 1200.0 * t) * np.exp(-t * 180.0)
    bd = quantize_12bit(bd)

    # 1: Snare Drum (SD) - resonant dual body + bright filtered noise burst
    n_sd = int(sample_rate * 0.18)
    t = np.arange(n_sd, dtype=np.float64) / sample_rate
    body = (0.7 * np.sin(2.0 * np.pi * 185.0 * t) + 0.3 * np.sin(2.0 * np.pi * 330.0 * t)) * np.exp(-t * 28.0)
    noise = rng.uniform(-1.0, 1.0, n_sd)
    # Simple high-pass emphasis on snare wires
    hp_noise = np.diff(noise, prepend=0.0) * 0.7 + noise * 0.3
    sd = body + 0.85 * hp_noise * np.exp(-t * 18.0)
    sd = quantize_12bit(sd)

    # 2: Top Cymbal (TOP) - shimmering inharmonic metallic ring + noise
    n_top = int(sample_rate * 0.45)
    t = np.arange(n_top, dtype=np.float64) / sample_rate
    ratios = (311.0, 466.0, 622.0, 880.0, 1245.0, 1760.0)
    metal = np.zeros(n_top, dtype=np.float64)
    for f in ratios:
        metal += np.sign(np.sin(2.0 * np.pi * f * t))
    metal /= len(ratios)
    cym_noise = np.diff(rng.uniform(-1.0, 1.0, n_top), prepend=0.0)
    top = (0.55 * metal + 0.45 * cym_noise) * np.exp(-t * 6.5)
    top = quantize_12bit(top)

    # 3: Hi-Hat (HH) - tight crisp metallic noise
    n_hh = int(sample_rate * 0.065)
    t = np.arange(n_hh, dtype=np.float64) / sample_rate
    hh_metal = (
        np.sign(np.sin(2.0 * np.pi * 3520.0 * t))
        + np.sign(np.sin(2.0 * np.pi * 5180.0 * t))
        + np.sign(np.sin(2.0 * np.pi * 7410.0 * t))
    ) / 3.0
    hh_noise = np.diff(rng.uniform(-1.0, 1.0, n_hh), prepend=0.0)
    hh = (0.45 * hh_metal + 0.55 * hh_noise) * np.exp(-t * 48.0)
    hh = quantize_12bit(hh)

    # 4: Tom-Tom (TOM) - warm pitched tom drop
    n_tom = int(sample_rate * 0.24)
    t = np.arange(n_tom, dtype=np.float64) / sample_rate
    freq_tom = 95.0 + 110.0 * np.exp(-t * 22.0)
    phase_tom = 2.0 * np.pi * np.cumsum(freq_tom) / sample_rate
    tom = np.sin(phase_tom) * np.exp(-t * 11.0)
    tom = quantize_12bit(tom)

    # 5: Rim Shot (RIM) - woody short bandpass knock
    n_rim = int(sample_rate * 0.055)
    t = np.arange(n_rim, dtype=np.float64) / sample_rate
    rim = (
        0.65 * np.sin(2.0 * np.pi * 460.0 * t)
        + 0.50 * np.sin(2.0 * np.pi * 1680.0 * t)
        + 0.25 * rng.uniform(-1.0, 1.0, n_rim)
    ) * np.exp(-t * 75.0)
    rim = quantize_12bit(rim)

    return (bd, sd, top, hh, tom, rim)


class RhythmUnit:
    """YM2608 6-channel RSS Rhythm generator (BD, SD, TOP, HH, TOM, RIM)."""

    def __init__(self, sample_rate: int = 44100) -> None:
        self.sample_rate = int(sample_rate)
        self._samples = _build_drum_samples(self.sample_rate)
        self.total_level: int = 63  # 0..63 (63 = max loudness)
        self.inst_level: list[int] = [31] * 6  # 0..31 (31 = max loudness)
        self.pan_left: list[bool] = [True] * 6
        self.pan_right: list[bool] = [True] * 6
        self._pos: list[int] = [-1] * 6  # -1 = inactive

    def reset(self) -> None:
        self.total_level = 63
        self.inst_level = [31] * 6
        self.pan_left = [True] * 6
        self.pan_right = [True] * 6
        self._pos = [-1] * 6

    def write_register(self, reg: int, val: int) -> None:
        reg &= 0xFF
        val &= 0xFF
        if reg == 0x10:
            is_dump = bool(val & 0x80)
            for i in range(6):
                if val & (1 << i):
                    self._pos[i] = -1 if is_dump else 0
        elif reg == 0x11:
            self.total_level = val & 0x3F
        elif 0x18 <= reg <= 0x1D:
            i = reg - 0x18
            self.pan_left[i] = bool(val & 0x80)
            self.pan_right[i] = bool(val & 0x40)
            self.inst_level[i] = val & 0x1F

    def render_stereo(self, num_samples: int) -> np.ndarray:
        """Render active rhythm channels into stereo float64 array (num_samples, 2)."""
        stereo = np.zeros((num_samples, 2), dtype=np.float64)
        if num_samples <= 0 or self.total_level == 0:
            return stereo

        # 0.75 dB attenuation per step down from max (TL=63, IL=31)
        master_atten_db = (63 - self.total_level) * 0.75
        for i in range(6):
            pos = self._pos[i]
            if pos < 0:
                continue
            buf = self._samples[i]
            rem = len(buf) - pos
            if rem <= 0:
                self._pos[i] = -1
                continue
            n = min(num_samples, rem)
            if self.inst_level[i] > 0:
                atten_db = master_atten_db + (31 - self.inst_level[i]) * 0.75
                gain = (10.0 ** (-atten_db / 20.0)) * 0.30
                chunk = buf[pos : pos + n] * gain
                if self.pan_left[i]:
                    stereo[:n, 0] += chunk
                if self.pan_right[i]:
                    stereo[:n, 1] += chunk
            self._pos[i] = pos + n if (pos + n) < len(buf) else -1

        return stereo
