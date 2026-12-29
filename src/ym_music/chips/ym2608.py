"""YM2608 (OPNA) sound chip emulator — NEC PC-9801."""

from __future__ import annotations

import numpy as np

from ym_music.chips.opn_common import OPNCore
from ym_music.chips.rhythm import RhythmUnit
from ym_music.chips.ssg import SSGChip
from ym_music.patches import FMPatch
from ym_music.theory import YM2608_CLOCK


class YM2608:
    """Register-level Yamaha YM2608 (OPNA) emulator.

    Features:
    - 6 channels x 4-operator FM synthesis (with 0x29 6-channel enable & clean 16-bit YM3016 DAC)
    - 3-channel AY-3-8910 / YM2149 SSG (Port 0 registers 0x00..0x0D)
    - 6-channel RSS Rhythm percussion (Port 0 registers 0x10..0x1D: BD, SD, TOP, HH, TOM, RIM)
    - Basic ADPCM-B register interface & PCM sample buffer (Port 1 registers 0x00..0x10)
    """

    def __init__(
        self,
        clock: int = YM2608_CLOCK,
        sample_rate: int = 44100,
        sch_enabled_default: bool = True,
    ) -> None:
        self.clock = int(clock)
        self.sample_rate = int(sample_rate)
        self.fm = OPNCore(
            clock=self.clock,
            sample_rate=self.sample_rate,
            dac_9bit=False,
            ladder_effect=False,
            channels_4_6_enabled=sch_enabled_default,
        )
        self.ssg = SSGChip(clock=self.clock, sample_rate=self.sample_rate)
        self.rhythm = RhythmUnit(sample_rate=self.sample_rate)
        self._sch_enabled_default = sch_enabled_default

        # ADPCM-B minimal register/playback state
        self._adpcm_regs = bytearray(0x11)
        self._adpcm_ram = bytearray(256 * 1024)
        self._adpcm_playing = False
        self._adpcm_pos = 0.0
        self._adpcm_level = 0xFF
        self._adpcm_pan_l = True
        self._adpcm_pan_r = True

    def reset(self) -> None:
        self.fm.reset()
        self.fm.channels_4_6_enabled = self._sch_enabled_default
        self.ssg.reset()
        self.rhythm.reset()
        self._adpcm_regs[:] = b"\x00" * len(self._adpcm_regs)
        self._adpcm_playing = False
        self._adpcm_pos = 0.0
        self._adpcm_level = 0xFF
        self._adpcm_pan_l = True
        self._adpcm_pan_r = True

    def load_patch(self, channel: int, patch: FMPatch, velocity: int = 127, pan: int | None = None) -> None:
        self.fm.load_patch(channel, patch, velocity=velocity, pan=pan)

    def set_frequency(self, channel: int, freq_hz: float) -> None:
        self.fm.set_frequency(channel, freq_hz)

    def key_on(self, channel: int, slot_mask: int = 0x0F) -> None:
        self.fm.key_on(channel, slot_mask=slot_mask)

    def key_off(self, channel: int) -> None:
        self.fm.key_off(channel)

    def load_adpcm_pcm(self, data: bytes, offset: int = 0) -> None:
        """Load 8-bit signed PCM sample bytes into ADPCM buffer for Port 1 playback."""
        end = min(len(self._adpcm_ram), offset + len(data))
        self._adpcm_ram[offset:end] = data[: end - offset]

    def write_register(self, port: int, reg: int, val: int) -> None:
        """Write an 8-bit register value to YM2608 Port 0 or Port 1."""
        port &= 1
        reg &= 0xFF
        val &= 0xFF

        if port == 0:
            # SSG registers 0x00..0x0D
            if reg <= 0x0D:
                self.ssg.write_register(reg, val)
                return
            # RSS Rhythm registers 0x10..0x1D
            if 0x10 <= reg <= 0x1D:
                self.rhythm.write_register(reg, val)
                return
            # SCH (6-channel FM enable) bit 7 on register 0x29
            if reg == 0x29:
                self.fm.channels_4_6_enabled = bool(val & 0x80)
                return
        else:
            # Port 1 ADPCM-B registers 0x00..0x10
            if reg <= 0x10:
                self._adpcm_regs[reg] = val
                if reg == 0x00:
                    if val & 0x01:  # Reset
                        self._adpcm_playing = False
                    elif val & 0x80:  # Start
                        start_addr = (self._adpcm_regs[0x02] | (self._adpcm_regs[0x03] << 8)) << 5
                        self._adpcm_pos = float(start_addr)
                        self._adpcm_playing = True
                elif reg == 0x01:
                    self._adpcm_pan_l = bool(val & 0x80)
                    self._adpcm_pan_r = bool(val & 0x40)
                elif reg == 0x0B:
                    self._adpcm_level = val
                return

        self.fm.write_register(port, reg, val)

    def _render_adpcm(self, num_samples: int) -> np.ndarray:
        stereo = np.zeros((num_samples, 2), dtype=np.float64)
        if not self._adpcm_playing or num_samples <= 0:
            return stereo
        delta_n = self._adpcm_regs[0x09] | (self._adpcm_regs[0x0A] << 8)
        if delta_n == 0:
            return stereo
        stop_addr = ((self._adpcm_regs[0x04] | (self._adpcm_regs[0x05] << 8)) + 1) << 5
        stop_addr = min(stop_addr, len(self._adpcm_ram))
        adpcm_rate = (self.clock / 144.0) * (delta_n / 65536.0)
        step = adpcm_rate / self.sample_rate
        gain = (self._adpcm_level / 255.0) * 0.25

        for i in range(num_samples):
            idx = int(self._adpcm_pos)
            if idx >= stop_addr:
                if self._adpcm_regs[0x00] & 0x10:  # Repeat
                    self._adpcm_pos = float((self._adpcm_regs[0x02] | (self._adpcm_regs[0x03] << 8)) << 5)
                    idx = int(self._adpcm_pos)
                else:
                    self._adpcm_playing = False
                    break
            byte_val = self._adpcm_ram[idx]
            signed = byte_val - 256 if byte_val >= 128 else byte_val
            sample = (signed / 128.0) * gain
            if self._adpcm_pan_l:
                stereo[i, 0] += sample
            if self._adpcm_pan_r:
                stereo[i, 1] += sample
            self._adpcm_pos += step

        return stereo

    def render_stereo(self, num_samples: int) -> np.ndarray:
        """Render combined FM + SSG + Rhythm + ADPCM into stereo float32 (num_samples, 2)."""
        stereo = self.fm.render_stereo(num_samples, skip_ch6=False, channel_gain=0.20).astype(np.float64)
        ssg_mono = self.ssg.render_mono(num_samples)
        stereo[:, 0] += ssg_mono
        stereo[:, 1] += ssg_mono
        stereo += self.rhythm.render_stereo(num_samples)
        if self._adpcm_playing:
            stereo += self._render_adpcm(num_samples)
        return np.clip(stereo, -1.0, 1.0).astype(np.float32)
