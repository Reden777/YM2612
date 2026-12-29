"""Shared Yamaha OPN2 (YM2612) / OPNA (YM2608) 6-channel 4-operator FM core.

Implements authentic register-driven FM synthesis:
- 6 channels x 4 operators (Op1..Op4)
- All 8 Yamaha routing algorithms (0..7)
- Operator 1 two-sample-averaged self-feedback (FB 0..7)
- Per-operator hardware ADSR/EG (TL, AR, D1R, D2R/SR, SL/D1L, RR, RS/KS, SSG-EG)
- Detune (DT1) and Multiplier (MUL, including 0 -> 0.5x)
- Global LFO (AM + FM vibrato)
- Stereo L/R panning per channel
- Channel 3 Special Mode (independent per-operator frequencies)
- Optional 9-bit YM2612 DAC quantization and ladder crossover effect
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ym_music.patches import FMPatch
from ym_music.theory import YM2612_CLOCK_NTSC, freq_to_opn_fnum_block

# Register slot offset (+0x00, +0x04, +0x08, +0x0C) -> logical operator index (0..3)
_REG_SLOT_TO_OP: dict[int, int] = {0: 0, 2: 1, 1: 2, 3: 3}

# Global LFO frequencies (Hz) for register 0x22 bits 0..2
_LFO_FREQS_HZ: tuple[float, ...] = (3.98, 5.56, 6.02, 6.37, 6.88, 9.63, 48.1, 72.2)

# LFO AM peak-to-peak attenuation in 10-bit EG units (0, 1.4, 5.9, 11.8 dB)
_LFO_AMS_ATTEN: tuple[float, ...] = (0.0, 15.0, 63.0, 126.0)

# LFO FM peak vibrato depth in fractional frequency shift (approx 0 .. +/- 80 cents)
_LFO_FMS_DEPTH: tuple[float, ...] = (0.0, 0.0020, 0.0040, 0.0058, 0.0082, 0.0116, 0.0235, 0.0470)

# Yamaha OPN2/OPNA detune magnitude table [dt_mag 0..3][keycode 0..31] (in phase ticks)
_DT_TABLE: tuple[tuple[int, ...], ...] = (
    (0,) * 32,
    (
        0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2,
        2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 8, 8, 8,
    ),
    (
        1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,
        5, 6, 6, 7, 8, 8, 9, 10, 11, 12, 13, 14, 16, 16, 16, 16,
    ),
    (
        2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7,
        8, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 20, 22, 22, 22, 22,
    ),
)

# Phase modulation scaling: full-scale operator output (1.0) modulates carrier by 4 cycles (8*pi rad)
_TWO_PI: float = 2.0 * math.pi
_MOD_DEPTH_RAD: float = 4.0 * _TWO_PI
_MAX_ATTEN: float = 1023.0
_ATTACK_CURVE_CONST: float = 16.0

# Envelope phase constants
EG_OFF = 0
EG_ATTACK = 1
EG_DECAY1 = 2
EG_DECAY2 = 3
EG_RELEASE = 4


def _eg_step_per_eg_tick(rate: int) -> float:
    """Average 10-bit attenuation step per hardware EG clock (fs / 3)."""
    if rate <= 0:
        return 0.0
    if rate >= 60:
        return 8.0
    if rate >= 48:
        base = float(1 << ((rate - 48) >> 2))
        frac = (1.0, 1.25, 1.5, 1.75)[rate & 3]
        return base * frac
    shift = 11 - (rate >> 2)
    frac = (0.5, 0.625, 0.75, 0.875)[rate & 3]
    return frac / float(1 << shift)


def _compute_keycode(block: int, fnum: int) -> int:
    """Compute 5-bit Yamaha OPN keycode (0..31) from Block (0..7) and 11-bit F-Number."""
    # Hardware F11 = bit 10, F10 = bit 9, F9 = bit 8, F8 = bit 7
    f11 = (fnum >> 10) & 1
    f10 = (fnum >> 9) & 1
    f9 = (fnum >> 8) & 1
    f8 = (fnum >> 7) & 1
    n0 = (f11 and (f10 or f9 or f8)) or (not f11 and f10 and f9 and f8)
    return ((block & 0x07) << 2) | (f11 << 1) | int(n0)


@dataclass
class FMOperator:
    """Runtime state of one OPN FM operator."""

    mul: int = 1
    dt: int = 0
    tl: int = 127
    rs: int = 0
    ar: int = 31
    am: int = 0
    d1r: int = 0
    d2r: int = 0
    sl: int = 0
    rr: int = 7
    ssg_eg: int = 0

    # Dynamic DSP state
    phase: float = 0.0  # Radians [0, 2*pi)
    eg_state: int = EG_OFF
    eg_atten: float = _MAX_ATTEN  # 0.0 (max) .. 1023.0 (silent)
    key_on: bool = False
    ssg_inverted: bool = False

    def reset(self) -> None:
        self.phase = 0.0
        self.eg_state = EG_OFF
        self.eg_atten = _MAX_ATTEN
        self.key_on = False
        self.ssg_inverted = False

    @property
    def sustain_atten(self) -> float:
        return 992.0 if self.sl >= 15 else float(self.sl * 32)

    def _effective_rate(self, param: int, keycode: int, is_rr: bool = False) -> int:
        if param <= 0:
            return 0
        ksr = keycode >> (3 - self.rs)
        base = (param * 4 + 2) if is_rr else (param * 2)
        return min(63, base + ksr)

    def set_key(self, on: bool, keycode: int) -> None:
        if on and not self.key_on:
            self.key_on = True
            self.phase = 0.0
            self.ssg_inverted = False
            eff_ar = self._effective_rate(self.ar, keycode)
            if eff_ar >= 62:
                self.eg_atten = 0.0
                self.eg_state = EG_DECAY1 if self.sustain_atten > 0.0 else EG_DECAY2
            else:
                self.eg_state = EG_ATTACK
        elif not on and self.key_on:
            self.key_on = False
            if self.eg_state != EG_OFF:
                self.eg_state = EG_RELEASE

    def compute_envelope_block(
        self,
        num_samples: int,
        keycode: int,
        eg_ticks_per_sample: float,
        lfo_am_atten: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute linear amplitude envelope [0..1] for `num_samples` with exact mid-block transitions."""
        if self.eg_state == EG_OFF and self.eg_atten >= _MAX_ATTEN:
            return np.zeros(num_samples, dtype=np.float64)

        atten = np.empty(num_samples, dtype=np.float64)
        idx = 0
        sl_target = self.sustain_atten
        ssg_enabled = bool(self.ssg_eg & 0x08)

        while idx < num_samples:
            rem = num_samples - idx
            state = self.eg_state

            if state == EG_OFF:
                atten[idx:] = _MAX_ATTEN
                self.eg_atten = _MAX_ATTEN
                break

            if state == EG_ATTACK:
                eff_ar = self._effective_rate(self.ar, keycode)
                if eff_ar >= 62 or self.eg_atten <= 0.0:
                    self.eg_atten = 0.0
                    self.eg_state = EG_DECAY1 if sl_target > 0.0 else EG_DECAY2
                    continue
                rate_per_sample = _eg_step_per_eg_tick(eff_ar) * eg_ticks_per_sample
                if rate_per_sample <= 0.0:
                    atten[idx:] = self.eg_atten
                    break
                # Exact analytical curve of dE/dt = -(E/16 + 1) * r
                # E(t) = (E0 + 16) * exp(-r * t / 16) - 16
                k = rate_per_sample / _ATTACK_CURVE_CONST
                t_hit = math.log((self.eg_atten + _ATTACK_CURVE_CONST) / _ATTACK_CURVE_CONST) / k
                n_seg = min(rem, max(1, int(math.ceil(t_hit))))
                t = np.arange(1, n_seg + 1, dtype=np.float64)
                seg = (self.eg_atten + _ATTACK_CURVE_CONST) * np.exp(-k * t) - _ATTACK_CURVE_CONST
                np.maximum(seg, 0.0, out=seg)
                atten[idx : idx + n_seg] = seg
                self.eg_atten = float(seg[-1])
                idx += n_seg
                if self.eg_atten <= 1e-6:
                    self.eg_atten = 0.0
                    self.eg_state = EG_DECAY1 if sl_target > 0.0 else EG_DECAY2
                continue

            if state == EG_DECAY1:
                if self.eg_atten >= sl_target:
                    self.eg_state = EG_DECAY2
                    continue
                eff_d1r = self._effective_rate(self.d1r, keycode)
                step = _eg_step_per_eg_tick(eff_d1r) * eg_ticks_per_sample
                if ssg_enabled:
                    step *= 4.0
                if step <= 0.0:
                    atten[idx:] = self.eg_atten
                    break
                samples_to_sl = (sl_target - self.eg_atten) / step
                n_seg = min(rem, max(1, int(math.ceil(samples_to_sl))))
                t = np.arange(1, n_seg + 1, dtype=np.float64)
                seg = np.minimum(self.eg_atten + step * t, sl_target)
                atten[idx : idx + n_seg] = seg
                self.eg_atten = float(seg[-1])
                idx += n_seg
                if self.eg_atten >= sl_target - 1e-6:
                    self.eg_atten = sl_target
                    self.eg_state = EG_DECAY2
                continue

            if state == EG_DECAY2:
                eff_d2r = self._effective_rate(self.d2r, keycode)
                step = _eg_step_per_eg_tick(eff_d2r) * eg_ticks_per_sample
                if ssg_enabled:
                    step *= 4.0
                if step <= 0.0:
                    atten[idx:] = self.eg_atten
                    break
                target = 512.0 if ssg_enabled else _MAX_ATTEN
                samples_to_end = max(0.0, (target - self.eg_atten) / step)
                n_seg = min(rem, max(1, int(math.ceil(samples_to_end))))
                t = np.arange(1, n_seg + 1, dtype=np.float64)
                seg = np.minimum(self.eg_atten + step * t, target)
                atten[idx : idx + n_seg] = seg
                self.eg_atten = float(seg[-1])
                idx += n_seg
                if self.eg_atten >= target - 1e-6:
                    if ssg_enabled:
                        # SSG-EG cycle boundary: bit 0 = HOLD, bit 1 = ALT
                        hold = bool(self.ssg_eg & 0x01)
                        alt = bool(self.ssg_eg & 0x02)
                        if alt:
                            self.ssg_inverted = not self.ssg_inverted
                        if hold:
                            self.eg_atten = 0.0 if self.ssg_inverted else _MAX_ATTEN
                            self.eg_state = EG_OFF if not self.ssg_inverted else EG_DECAY2
                            if self.ssg_inverted:
                                atten[idx:] = 0.0
                                break
                        else:
                            self.eg_atten = 0.0
                            self.eg_state = EG_DECAY1 if sl_target > 0.0 else EG_DECAY2
                    else:
                        self.eg_atten = _MAX_ATTEN
                        self.eg_state = EG_OFF
                continue

            if state == EG_RELEASE:
                eff_rr = self._effective_rate(self.rr, keycode, is_rr=True)
                step = _eg_step_per_eg_tick(eff_rr) * eg_ticks_per_sample
                if step <= 0.0:
                    atten[idx:] = self.eg_atten
                    break
                samples_to_end = max(0.0, (_MAX_ATTEN - self.eg_atten) / step)
                n_seg = min(rem, max(1, int(math.ceil(samples_to_end))))
                t = np.arange(1, n_seg + 1, dtype=np.float64)
                seg = np.minimum(self.eg_atten + step * t, _MAX_ATTEN)
                atten[idx : idx + n_seg] = seg
                self.eg_atten = float(seg[-1])
                idx += n_seg
                if self.eg_atten >= _MAX_ATTEN - 1e-6:
                    self.eg_atten = _MAX_ATTEN
                    self.eg_state = EG_OFF

        # Apply SSG-EG attack/inversion bit (bit 2 = ATT)
        if ssg_enabled and (bool(self.ssg_eg & 0x04) ^ self.ssg_inverted):
            atten = np.clip(512.0 - atten, 0.0, _MAX_ATTEN)

        total_atten = atten + float(self.tl * 8)
        if self.am and lfo_am_atten is not None:
            total_atten = total_atten + lfo_am_atten

        # Yamaha 10-bit exponential DAC curve: 64 steps = -6.02 dB (factor of 0.5)
        amp = np.where(total_atten >= _MAX_ATTEN, 0.0, np.exp2(-total_atten / 64.0))
        return amp


@dataclass
class FMChannel:
    """One 4-operator Yamaha OPN2 / OPNA FM channel."""

    operators: list[FMOperator] = field(default_factory=lambda: [FMOperator() for _ in range(4)])
    algorithm: int = 0
    feedback: int = 0
    fnum: int = 0
    block: int = 0
    fnum_latch: int = 0  # Latched MSB + Block from 0xA4..0xA6 before 0xA0..0xA2 write
    pan_left: bool = True
    pan_right: bool = True
    ams: int = 0
    fms: int = 0
    # Op1 two-sample feedback history
    op1_out0: float = 0.0
    op1_out1: float = 0.0
    # Channel 3 Special Mode per-operator fnum/block (index 0..2 = Op1..Op3; Op4 uses main fnum/block)
    special_fnum: list[int] = field(default_factory=lambda: [0, 0, 0])
    special_block: list[int] = field(default_factory=lambda: [0, 0, 0])
    special_latch: list[int] = field(default_factory=lambda: [0, 0, 0])

    def reset(self) -> None:
        for op in self.operators:
            op.reset()
        self.algorithm = 0
        self.feedback = 0
        self.fnum = 0
        self.block = 0
        self.fnum_latch = 0
        self.pan_left = True
        self.pan_right = True
        self.ams = 0
        self.fms = 0
        self.op1_out0 = 0.0
        self.op1_out1 = 0.0
        self.special_fnum = [0, 0, 0]
        self.special_block = [0, 0, 0]
        self.special_latch = [0, 0, 0]

    @property
    def is_active(self) -> bool:
        return any(op.eg_state != EG_OFF for op in self.operators)


class OPNCore:
    """Shared 6-channel x 4-operator Yamaha OPN2/OPNA FM synthesis engine."""

    def __init__(
        self,
        clock: int = YM2612_CLOCK_NTSC,
        sample_rate: int = 44100,
        dac_9bit: bool = True,
        ladder_effect: bool = False,
        channels_4_6_enabled: bool = True,
    ) -> None:
        self.clock = int(clock)
        self.sample_rate = int(sample_rate)
        self.dac_9bit = bool(dac_9bit)
        self.ladder_effect = bool(ladder_effect)
        self.channels_4_6_enabled = bool(channels_4_6_enabled)

        self.channels: list[FMChannel] = [FMChannel() for _ in range(6)]
        self.ch3_special_mode: bool = False

        # Global LFO state
        self.lfo_enabled: bool = False
        self.lfo_freq_idx: int = 0
        self.lfo_phase: float = 0.0

        # Hardware FM sample rate & EG clock ratio
        self._fm_rate = self.clock / 144.0
        self._eg_ticks_per_sample = (self._fm_rate / 3.0) / self.sample_rate

    def reset(self) -> None:
        for ch in self.channels:
            ch.reset()
        self.ch3_special_mode = False
        self.lfo_enabled = False
        self.lfo_freq_idx = 0
        self.lfo_phase = 0.0

    def load_patch(self, channel: int, patch: FMPatch, velocity: int = 127, pan: int | None = None) -> None:
        """Convenience helper to write a complete FMPatch onto FM channel 0..5 via registers."""
        for port, reg, val in patch.to_register_writes(channel, velocity=velocity, pan=pan):
            self.write_register(port, reg, val)

    def set_frequency(self, channel: int, freq_hz: float) -> None:
        """Convenience helper to program hardware F-Num & Block for `freq_hz` on FM channel 0..5."""
        fnum, block = freq_to_opn_fnum_block(freq_hz, clock=self.clock)
        port = 0 if channel < 3 else 1
        ch_reg = channel % 3
        self.write_register(port, 0xA4 + ch_reg, ((block & 0x07) << 3) | ((fnum >> 8) & 0x07))
        self.write_register(port, 0xA0 + ch_reg, fnum & 0xFF)

    def key_on(self, channel: int, slot_mask: int = 0x0F) -> None:
        """Trigger Key On via register 0x28 for FM channel 0..5."""
        ch_code = channel if channel < 3 else (channel + 1)
        self.write_register(0, 0x28, ((slot_mask & 0x0F) << 4) | ch_code)

    def key_off(self, channel: int) -> None:
        """Trigger Key Off via register 0x28 for FM channel 0..5."""
        ch_code = channel if channel < 3 else (channel + 1)
        self.write_register(0, 0x28, ch_code)

    def write_register(self, port: int, reg: int, val: int) -> None:
        """Write an 8-bit value to an OPN2/OPNA FM register (port 0 or 1)."""
        port &= 1
        reg &= 0xFF
        val &= 0xFF

        # Global Port 0 FM control registers
        if port == 0:
            if reg == 0x22:
                self.lfo_enabled = bool(val & 0x08)
                self.lfo_freq_idx = val & 0x07
                if not self.lfo_enabled:
                    self.lfo_phase = 0.0
                return
            if reg == 0x27:
                self.ch3_special_mode = bool(val & 0xC0)
                return
            if reg == 0x28:
                ch_bits = val & 0x07
                if ch_bits in (3, 7):
                    return
                ch_idx = ch_bits if ch_bits < 3 else (ch_bits - 1)
                ch = self.channels[ch_idx]
                slot_mask = (val >> 4) & 0x0F
                for op_idx in range(4):
                    on = bool(slot_mask & (1 << op_idx))
                    if ch_idx == 2 and self.ch3_special_mode and op_idx < 3:
                        kc = _compute_keycode(ch.special_block[op_idx], ch.special_fnum[op_idx])
                    else:
                        kc = _compute_keycode(ch.block, ch.fnum)
                    if op_idx == 0 and on and not ch.operators[0].key_on:
                        ch.op1_out0 = 0.0
                        ch.op1_out1 = 0.0
                    ch.operators[op_idx].set_key(on, kc)
                return

        ch_offset = reg & 0x03
        if ch_offset == 3:
            return
        ch_idx = (port * 3) + ch_offset
        ch = self.channels[ch_idx]

        # Per-operator registers 0x30..0x9F
        if 0x30 <= reg <= 0x9F:
            slot_group = (reg >> 2) & 0x03
            op = ch.operators[_REG_SLOT_TO_OP[slot_group]]
            base = reg & 0xF0
            if base == 0x30:
                op.dt = (val >> 4) & 0x07
                op.mul = val & 0x0F
            elif base == 0x40:
                op.tl = val & 0x7F
            elif base == 0x50:
                op.rs = (val >> 6) & 0x03
                op.ar = val & 0x1F
            elif base == 0x60:
                op.am = (val >> 7) & 0x01
                op.d1r = val & 0x1F
            elif base == 0x70:
                op.d2r = val & 0x1F
            elif base == 0x80:
                op.sl = (val >> 4) & 0x0F
                op.rr = val & 0x0F
            elif base == 0x90:
                op.ssg_eg = val & 0x0F
            return

        # Per-channel frequency registers
        if 0xA4 <= reg <= 0xA6:
            ch.fnum_latch = val
            return
        if 0xA0 <= reg <= 0xA2:
            ch.block = (ch.fnum_latch >> 3) & 0x07
            ch.fnum = ((ch.fnum_latch & 0x07) << 8) | val
            return

        # Channel 3 Special Mode per-operator frequency registers (Port 0 only)
        if port == 0:
            # 0xA9/0xAD -> Op1 (idx 0), 0xAA/0xAE -> Op2 (idx 1), 0xA8/0xAC -> Op3 (idx 2)
            special_map_hi = {0xAD: 0, 0xAE: 1, 0xAC: 2}
            special_map_lo = {0xA9: 0, 0xAA: 1, 0xA8: 2}
            if reg in special_map_hi:
                self.channels[2].special_latch[special_map_hi[reg]] = val
                return
            if reg in special_map_lo:
                s_idx = special_map_lo[reg]
                c3 = self.channels[2]
                c3.special_block[s_idx] = (c3.special_latch[s_idx] >> 3) & 0x07
                c3.special_fnum[s_idx] = ((c3.special_latch[s_idx] & 0x07) << 8) | val
                return

        # Algorithm & Feedback
        if 0xB0 <= reg <= 0xB2:
            ch.feedback = (val >> 3) & 0x07
            ch.algorithm = val & 0x07
            return

        # Stereo Panning & LFO Sensitivity
        if 0xB4 <= reg <= 0xB6:
            ch.pan_left = bool(val & 0x80)
            ch.pan_right = bool(val & 0x40)
            ch.ams = (val >> 4) & 0x03
            ch.fms = val & 0x07
            return

    def _operator_phase_block(
        self,
        op: FMOperator,
        fnum: int,
        block: int,
        num_samples: int,
        lfo_pm: np.ndarray | None,
    ) -> np.ndarray:
        """Generate continuous phase vector (radians) for `num_samples` and advance op.phase."""
        keycode = _compute_keycode(block, fnum)
        dt_mag = op.dt & 0x03
        dt_delta = _DT_TABLE[dt_mag][keycode]
        if op.dt & 0x04:
            dt_delta = -dt_delta

        # Exact hardware phase increment per FM clock (20-bit phase accumulator -> 2*pi)
        base_inc_ticks = ((fnum << block) >> 1) + dt_delta
        if base_inc_ticks < 0:
            base_inc_ticks = 0
        mul_factor = 0.5 if op.mul == 0 else float(op.mul)
        inc_per_fm_sample = (base_inc_ticks * mul_factor) / float(1 << 20)
        # Convert from FM clock rate to output sample_rate
        inc_rad = inc_per_fm_sample * (self._fm_rate / self.sample_rate) * _TWO_PI

        if lfo_pm is None:
            idx = np.arange(num_samples, dtype=np.float64)
            phases = op.phase + inc_rad * idx
            op.phase = float((op.phase + inc_rad * num_samples) % _TWO_PI)
            return phases

        step_arr = inc_rad * (1.0 + lfo_pm)
        cum = np.cumsum(step_arr)
        phases = op.phase + cum - step_arr
        op.phase = float((op.phase + float(cum[-1])) % _TWO_PI)
        return phases

    def _render_op1_feedback(
        self,
        ch: FMChannel,
        phases: np.ndarray,
        env: np.ndarray,
    ) -> np.ndarray:
        """Evaluate Operator 1 with authentic 2-sample-averaged self-feedback."""
        if ch.feedback == 0:
            out = np.sin(phases) * env
            if len(out) >= 2:
                ch.op1_out1 = float(out[-2])
                ch.op1_out0 = float(out[-1])
            elif len(out) == 1:
                ch.op1_out1 = ch.op1_out0
                ch.op1_out0 = float(out[-1])
            return out

        # Hardware feedback modulation depth: (y0 + y1) * 0.5 * pi * 2^(fb - 5)
        fb_gain = 0.5 * math.pi * (2.0 ** (ch.feedback - 5))
        out = np.empty(len(phases), dtype=np.float64)
        y0 = ch.op1_out0
        y1 = ch.op1_out1
        sin = math.sin
        p_list = phases.tolist()
        e_list = env.tolist()
        for i in range(len(p_list)):
            y = sin(p_list[i] + (y0 + y1) * fb_gain) * e_list[i]
            y1 = y0
            y0 = y
            out[i] = y
        ch.op1_out0 = y0
        ch.op1_out1 = y1
        return out

    def _quantize_channel(self, signal: np.ndarray) -> np.ndarray:
        """Apply optional YM2612 9-bit DAC quantization and ladder crossover effect."""
        if not self.dac_9bit:
            return signal
        # YM2612 9-bit signed DAC: 256 levels per polarity
        scaled = np.clip(signal, -1.0, 1.0) * 255.0
        q = np.trunc(scaled)
        if self.ladder_effect:
            # Subtle crossover discontinuity near 0 characteristic of discrete YM2612 DAC
            q = np.where(q >= 0.0, q + 1.0, q - 1.0) / 256.0
        else:
            q = q / 255.0
        return q

    def render_channel(
        self,
        ch_idx: int,
        num_samples: int,
        lfo_sin: np.ndarray | None,
        lfo_tri: np.ndarray | None,
    ) -> tuple[np.ndarray, bool, bool]:
        """Render a single FM channel (mono signal + pan_left, pan_right)."""
        ch = self.channels[ch_idx]
        if num_samples <= 0 or not ch.is_active:
            return (np.zeros(num_samples, dtype=np.float64), ch.pan_left, ch.pan_right)
        if ch_idx >= 3 and not self.channels_4_6_enabled:
            return (np.zeros(num_samples, dtype=np.float64), ch.pan_left, ch.pan_right)

        # Per-channel LFO modulation vectors
        lfo_am = (lfo_tri * _LFO_AMS_ATTEN[ch.ams]) if (lfo_tri is not None and ch.ams > 0) else None
        lfo_pm = (lfo_sin * _LFO_FMS_DEPTH[ch.fms]) if (lfo_sin is not None and ch.fms > 0) else None

        phases: list[np.ndarray] = []
        envs: list[np.ndarray] = []
        for op_idx, op in enumerate(ch.operators):
            if ch_idx == 2 and self.ch3_special_mode and op_idx < 3:
                fnum = ch.special_fnum[op_idx]
                block = ch.special_block[op_idx]
            else:
                fnum = ch.fnum
                block = ch.block
            kc = _compute_keycode(block, fnum)
            phases.append(self._operator_phase_block(op, fnum, block, num_samples, lfo_pm))
            envs.append(op.compute_envelope_block(num_samples, kc, self._eg_ticks_per_sample, lfo_am))

        # Evaluate Op1 (with optional self-feedback)
        o1 = self._render_op1_feedback(ch, phases[0], envs[0])

        # Route all 8 authentic Yamaha OPN2 / OPNA FM algorithms
        alg = ch.algorithm
        m = _MOD_DEPTH_RAD
        if alg == 0:
            # 1 -> 2 -> 3 -> 4
            o2 = np.sin(phases[1] + o1 * m) * envs[1]
            o3 = np.sin(phases[2] + o2 * m) * envs[2]
            out = np.sin(phases[3] + o3 * m) * envs[3]
        elif alg == 1:
            # (1 + 2) -> 3 -> 4
            o2 = np.sin(phases[1]) * envs[1]
            o3 = np.sin(phases[2] + (o1 + o2) * m) * envs[2]
            out = np.sin(phases[3] + o3 * m) * envs[3]
        elif alg == 2:
            # (1 + (2 -> 3)) -> 4
            o2 = np.sin(phases[1]) * envs[1]
            o3 = np.sin(phases[2] + o2 * m) * envs[2]
            out = np.sin(phases[3] + (o1 + o3) * m) * envs[3]
        elif alg == 3:
            # ((1 -> 2) + 3) -> 4
            o2 = np.sin(phases[1] + o1 * m) * envs[1]
            o3 = np.sin(phases[2]) * envs[2]
            out = np.sin(phases[3] + (o2 + o3) * m) * envs[3]
        elif alg == 4:
            # (1 -> 2) + (3 -> 4)
            o2 = np.sin(phases[1] + o1 * m) * envs[1]
            o3 = np.sin(phases[2]) * envs[2]
            o4 = np.sin(phases[3] + o3 * m) * envs[3]
            out = np.clip(o2 + o4, -1.0, 1.0)
        elif alg == 5:
            # 1 -> (2 + 3 + 4)
            mod1 = o1 * m
            o2 = np.sin(phases[1] + mod1) * envs[1]
            o3 = np.sin(phases[2] + mod1) * envs[2]
            o4 = np.sin(phases[3] + mod1) * envs[3]
            out = np.clip(o2 + o3 + o4, -1.0, 1.0)
        elif alg == 6:
            # (1 -> 2) + 3 + 4
            o2 = np.sin(phases[1] + o1 * m) * envs[1]
            o3 = np.sin(phases[2]) * envs[2]
            o4 = np.sin(phases[3]) * envs[3]
            out = np.clip(o2 + o3 + o4, -1.0, 1.0)
        else:
            # Alg 7: 1 + 2 + 3 + 4
            o2 = np.sin(phases[1]) * envs[1]
            o3 = np.sin(phases[2]) * envs[2]
            o4 = np.sin(phases[3]) * envs[3]
            out = np.clip(o1 + o2 + o3 + o4, -1.0, 1.0)

        out = self._quantize_channel(out)
        return (out, ch.pan_left, ch.pan_right)

    def render_stereo(
        self,
        num_samples: int,
        skip_ch6: bool = False,
        channel_gain: float = 0.22,
    ) -> np.ndarray:
        """Render all active FM channels into a stereo float32 buffer of shape (num_samples, 2)."""
        stereo = np.zeros((num_samples, 2), dtype=np.float64)
        if num_samples <= 0:
            return stereo.astype(np.float32)

        lfo_sin: np.ndarray | None = None
        lfo_tri: np.ndarray | None = None
        if self.lfo_enabled:
            lfo_hz = _LFO_FREQS_HZ[self.lfo_freq_idx]
            inc = _TWO_PI * lfo_hz / self.sample_rate
            lfo_phases = self.lfo_phase + inc * np.arange(num_samples, dtype=np.float64)
            self.lfo_phase = float((self.lfo_phase + inc * num_samples) % _TWO_PI)
            lfo_sin = np.sin(lfo_phases)
            # Triangle 0..1 attenuation envelope for AM
            lfo_tri = 0.5 * (1.0 - np.cos(lfo_phases))

        for ch_idx in range(6):
            if skip_ch6 and ch_idx == 5:
                continue
            sig, pan_l, pan_r = self.render_channel(ch_idx, num_samples, lfo_sin, lfo_tri)
            if pan_l:
                stereo[:, 0] += sig * channel_gain
            if pan_r:
                stereo[:, 1] += sig * channel_gain

        return stereo.astype(np.float32)
