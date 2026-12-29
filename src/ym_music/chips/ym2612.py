"""YM2612 (OPN2) sound chip emulator — Sega Mega Drive / Genesis."""

from __future__ import annotations

import numpy as np

from ym_music.chips.opn_common import OPNCore
from ym_music.patches import FMPatch
from ym_music.theory import YM2612_CLOCK_NTSC


class YM2612:
    """Register-level Yamaha YM2612 (OPN2) emulator.

    Features:
    - 6 channels x 4-operator FM synthesis (8 algorithms, Op1 feedback, hardware EG, LFO, stereo pan)
    - 9-bit per-channel DAC quantization (+ optional crossover ladder effect)
    - Channel 6 8-bit PCM DAC mode (register 0x2B enable, 0x2A unsigned 8-bit sample)
    """

    def __init__(
        self,
        clock: int = YM2612_CLOCK_NTSC,
        sample_rate: int = 44100,
        dac_9bit: bool = True,
        ladder_effect: bool = False,
    ) -> None:
        self.clock = int(clock)
        self.sample_rate = int(sample_rate)
        self.fm = OPNCore(
            clock=self.clock,
            sample_rate=self.sample_rate,
            dac_9bit=dac_9bit,
            ladder_effect=ladder_effect,
            channels_4_6_enabled=True,
        )
        self.dac_enabled: bool = False
        self.dac_sample: int = 0x80  # 8-bit unsigned; 0x80 = silence

    def reset(self) -> None:
        self.fm.reset()
        self.dac_enabled = False
        self.dac_sample = 0x80

    def load_patch(self, channel: int, patch: FMPatch, velocity: int = 127, pan: int | None = None) -> None:
        self.fm.load_patch(channel, patch, velocity=velocity, pan=pan)

    def set_frequency(self, channel: int, freq_hz: float) -> None:
        self.fm.set_frequency(channel, freq_hz)

    def key_on(self, channel: int, slot_mask: int = 0x0F) -> None:
        self.fm.key_on(channel, slot_mask=slot_mask)

    def key_off(self, channel: int) -> None:
        self.fm.key_off(channel)

    def write_register(self, port: int, reg: int, val: int) -> None:
        """Write an 8-bit register value to YM2612 Port 0 or Port 1."""
        port &= 1
        reg &= 0xFF
        val &= 0xFF

        if port == 0:
            if reg == 0x2A:
                self.dac_sample = val
                return
            if reg == 0x2B:
                self.dac_enabled = bool(val & 0x80)
                return

        self.fm.write_register(port, reg, val)

    def render_stereo(self, num_samples: int) -> np.ndarray:
        """Render `num_samples` stereo float32 frames (shape: (num_samples, 2))."""
        stereo = self.fm.render_stereo(num_samples, skip_ch6=self.dac_enabled, channel_gain=0.22)
        if self.dac_enabled and num_samples > 0:
            dac_val = ((self.dac_sample - 128) / 128.0) * 0.28
            ch6 = self.fm.channels[5]
            if ch6.pan_left:
                stereo[:, 0] += dac_val
            if ch6.pan_right:
                stereo[:, 1] += dac_val
        return np.clip(stereo, -1.0, 1.0).astype(np.float32)
