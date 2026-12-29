"""AY-3-8910 / YM2149 SSG (Software-Controlled Sound Generator) for YM2608."""

from __future__ import annotations

import numpy as np

from ym_music.theory import YM2608_CLOCK

# Logarithmic 16-level SSG DAC volume table (approx -3 dB per 2 steps, hardware accurate)
_SSG_VOL_TABLE: np.ndarray = np.array(
    [
        0.0000, 0.0078, 0.0110, 0.0156,
        0.0221, 0.0312, 0.0442, 0.0625,
        0.0884, 0.1250, 0.1768, 0.2500,
        0.3536, 0.5000, 0.7071, 1.0000,
    ],
    dtype=np.float64,
)


class SSGChip:
    """YM2608 internal 3-channel SSG (registers 0x00..0x0D on Port 0).

    Features:
    - 3 square-wave tone channels (12-bit periods, clock / (64 * period))
    - 17-bit Galois LFSR noise generator (5-bit period)
    - Active-low tone/noise mixer (register 0x07)
    - 16-shape hardware envelope generator (registers 0x0B..0x0D)
    """

    def __init__(self, clock: int = YM2608_CLOCK, sample_rate: int = 44100) -> None:
        self.clock = int(clock)
        self.sample_rate = int(sample_rate)
        self.regs = bytearray(16)
        self.regs[0x07] = 0x3F  # All tone & noise muted by default (active-low!)

        self._tone_phase = [0.0, 0.0, 0.0]
        self._noise_phase = 0.0
        self._noise_lfsr = 0x1FFFF
        self._noise_bit = 1

        self._env_phase = 0.0
        self._env_step = 0
        self._env_holding = False
        self._env_attack = False
        self._env_cont = False
        self._env_alt = False
        self._env_hold = False

    def reset(self) -> None:
        self.regs[:] = b"\x00" * 16
        self.regs[0x07] = 0x3F
        self._tone_phase = [0.0, 0.0, 0.0]
        self._noise_phase = 0.0
        self._noise_lfsr = 0x1FFFF
        self._noise_bit = 1
        self._env_phase = 0.0
        self._env_step = 0
        self._env_holding = False

    def write_register(self, reg: int, val: int) -> None:
        reg &= 0x0F
        val &= 0xFF
        self.regs[reg] = val
        if reg == 0x0D:
            # Restart envelope generator
            self._env_cont = bool(val & 0x08)
            self._env_attack = bool(val & 0x04)
            self._env_alt = bool(val & 0x02)
            self._env_hold = bool(val & 0x01)
            self._env_phase = 0.0
            self._env_step = 0 if self._env_attack else 15
            self._env_holding = False

    def _tone_period(self, ch: int) -> int:
        return self.regs[ch * 2] | ((self.regs[ch * 2 + 1] & 0x0F) << 8)

    def _noise_period(self) -> int:
        return max(1, self.regs[0x06] & 0x1F)

    def _env_period(self) -> int:
        return max(1, self.regs[0x0B] | (self.regs[0x0C] << 8))

    def _advance_noise_block(self, num_samples: int) -> np.ndarray:
        """Generate 17-bit LFSR noise vector (0 or 1) for `num_samples`."""
        np_val = self._noise_period()
        # Noise updates at clock / (64 * NP) Hz
        inc = (self.clock / (64.0 * np_val)) / self.sample_rate
        out = np.empty(num_samples, dtype=np.float64)
        phase = self._noise_phase
        lfsr = self._noise_lfsr
        bit = self._noise_bit
        for i in range(num_samples):
            phase += inc
            while phase >= 1.0:
                phase -= 1.0
                fb = ((lfsr & 1) ^ ((lfsr >> 3) & 1))
                lfsr = (lfsr >> 1) | (fb << 16)
                bit = lfsr & 1
            out[i] = float(bit)
        self._noise_phase = phase
        self._noise_lfsr = lfsr
        self._noise_bit = bit
        return out

    def _advance_env_block(self, num_samples: int) -> np.ndarray:
        """Generate hardware envelope volume vector [0..1] for `num_samples`."""
        ep = self._env_period()
        # Envelope step clock: clock / (1024 * EP) for 16-step cycle (or /512 for 32-step)
        # AY-3-8910 clocks each 1/16 step at f_ssg / (16 * EP) = clock / (64 * 16 * EP) = clock / (1024 * EP)
        # Wait: standard AY envelope period = 256 * EP SSG clocks per full 16-step ramp -> 16 * EP per step!
        inc = (self.clock / (64.0 * ep)) / self.sample_rate
        out = np.empty(num_samples, dtype=np.float64)
        phase = self._env_phase
        step = self._env_step
        holding = self._env_holding
        attack = self._env_attack
        cont = self._env_cont
        alt = self._env_alt
        hold = self._env_hold

        for i in range(num_samples):
            if not holding:
                phase += inc
                while phase >= 1.0 and not holding:
                    phase -= 1.0
                    if attack:
                        step += 1
                        if step > 15:
                            if not cont:
                                step = 0
                                holding = True
                            elif hold:
                                step = 0 if alt else 15
                                holding = True
                            elif alt:
                                attack = False
                                step = 15
                            else:
                                step = 0
                    else:
                        step -= 1
                        if step < 0:
                            if not cont:
                                step = 0
                                holding = True
                            elif hold:
                                step = 15 if alt else 0
                                holding = True
                            elif alt:
                                attack = True
                                step = 0
                            else:
                                step = 15
            out[i] = _SSG_VOL_TABLE[max(0, min(15, step))]

        self._env_phase = phase
        self._env_step = step
        self._env_holding = holding
        self._env_attack = attack
        return out

    def render_mono(self, num_samples: int) -> np.ndarray:
        """Render 3-channel SSG mix as mono float64 buffer of length `num_samples`."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float64)

        mixer = self.regs[0x07]
        any_noise = any(
            (not (mixer & (1 << (3 + ch)))) and (self.regs[0x08 + ch] & 0x1F) != 0
            for ch in range(3)
        )
        any_env = any(bool(self.regs[0x08 + ch] & 0x10) for ch in range(3))

        noise_vec = self._advance_noise_block(num_samples) if any_noise else None
        env_vec = self._advance_env_block(num_samples) if any_env else None

        mix = np.zeros(num_samples, dtype=np.float64)
        idx = np.arange(num_samples, dtype=np.float64)

        for ch in range(3):
            amp_reg = self.regs[0x08 + ch]
            use_env = bool(amp_reg & 0x10)
            vol_idx = amp_reg & 0x0F
            if not use_env and vol_idx == 0:
                continue

            tone_disabled = bool(mixer & (1 << ch))
            noise_disabled = bool(mixer & (1 << (3 + ch)))

            if not tone_disabled:
                tp = self._tone_period(ch)
                if tp == 0:
                    tone_wave = np.ones(num_samples, dtype=np.float64)
                else:
                    freq = self.clock / (64.0 * tp)
                    inc = freq / self.sample_rate
                    phases = (self._tone_phase[ch] + inc * idx) % 1.0
                    self._tone_phase[ch] = float((self._tone_phase[ch] + inc * num_samples) % 1.0)
                    tone_wave = np.where(phases < 0.5, 1.0, 0.0)
            else:
                tone_wave = np.ones(num_samples, dtype=np.float64)

            if not noise_disabled and noise_vec is not None:
                gate = tone_wave * noise_vec
            else:
                gate = tone_wave

            # Convert unipolar 0/1 SSG gate to centered bipolar -1/+1 for clean mixing
            bipolar = gate * 2.0 - 1.0
            if use_env and env_vec is not None:
                mix += bipolar * env_vec
            else:
                mix += bipolar * _SSG_VOL_TABLE[vol_idx]

        return mix * 0.14
