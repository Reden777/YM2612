"""YM2612 / YM2608 4-operator FM patch definitions, register encoding, and preset bank."""

from __future__ import annotations

from dataclasses import dataclass, replace

# Authentic Yamaha OPN2/OPNA operator register offset order:
# Op1 (S1) = +0x00, Op2 (S2) = +0x08, Op3 (S3) = +0x04, Op4 (S4) = +0x0C
OPERATOR_REG_OFFSETS: tuple[int, int, int, int] = (0x00, 0x08, 0x04, 0x0C)

# Which of (Op1, Op2, Op3, Op4) connect directly to the channel output for Algorithms 0..7
ALGORITHM_CARRIERS: tuple[tuple[bool, bool, bool, bool], ...] = (
    (False, False, False, True),   # Alg 0: 1 -> 2 -> 3 -> 4
    (False, False, False, True),   # Alg 1: (1 + 2) -> 3 -> 4
    (False, False, False, True),   # Alg 2: (1 + (2 -> 3)) -> 4
    (False, False, False, True),   # Alg 3: ((1 -> 2) + 3) -> 4
    (False, True, False, True),    # Alg 4: (1 -> 2) + (3 -> 4)
    (False, True, True, True),     # Alg 5: 1 -> (2 + 3 + 4)
    (False, True, True, True),     # Alg 6: (1 -> 2) + 3 + 4
    (True, True, True, True),      # Alg 7: 1 + 2 + 3 + 4
)


def _clamp(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(val)))


@dataclass(frozen=True)
class OperatorParams:
    """Parameters for a single Yamaha OPN2/OPNA FM operator.

    All fields match authentic hardware register bit widths:
        mul:    0..15  (0 = 0.5x frequency multiplier, 1..15 = 1x..15x)
        dt:     0..7   (Detune: 0..3 = +0..+3, 4..7 = -0..-3)
        tl:     0..127 (Total Level attenuation in 0.75 dB steps; 0 = loudest, 127 = silent)
        rs:     0..3   (Rate Scaling / Key Scaling)
        ar:     0..31  (Attack Rate; 31 = instant)
        am:     0..1   (LFO Amplitude Modulation enable)
        d1r:    0..31  (First Decay Rate)
        d2r:    0..31  (Second Decay / Sustain Rate; 0 = hold forever at SL)
        sl:     0..15  (Sustain Level / D1L; 0 = 0 dB, 1..14 = 3..42 dB, 15 = 93 dB)
        rr:     0..15  (Release Rate; 15 = fastest)
        ssg_eg: 0..15  (SSG-EG mode register; 0 = disabled)
    """

    mul: int = 1
    dt: int = 0
    tl: int = 0
    rs: int = 0
    ar: int = 31
    am: int = 0
    d1r: int = 0
    d2r: int = 0
    sl: int = 0
    rr: int = 7
    ssg_eg: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mul", _clamp(self.mul, 0, 15))
        object.__setattr__(self, "dt", _clamp(self.dt, 0, 7))
        object.__setattr__(self, "tl", _clamp(self.tl, 0, 127))
        object.__setattr__(self, "rs", _clamp(self.rs, 0, 3))
        object.__setattr__(self, "ar", _clamp(self.ar, 0, 31))
        object.__setattr__(self, "am", _clamp(self.am, 0, 1))
        object.__setattr__(self, "d1r", _clamp(self.d1r, 0, 31))
        object.__setattr__(self, "d2r", _clamp(self.d2r, 0, 31))
        object.__setattr__(self, "sl", _clamp(self.sl, 0, 15))
        object.__setattr__(self, "rr", _clamp(self.rr, 0, 15))
        object.__setattr__(self, "ssg_eg", _clamp(self.ssg_eg, 0, 15))


@dataclass(frozen=True)
class FMPatch:
    """Complete 4-operator YM2612 / YM2608 voice patch."""

    name: str
    algorithm: int
    feedback: int
    operators: tuple[OperatorParams, OperatorParams, OperatorParams, OperatorParams]
    ams: int = 0
    fms: int = 0
    pan: int = 3  # 0=mute, 1=R, 2=L, 3=LR

    def __post_init__(self) -> None:
        if len(self.operators) != 4:
            raise ValueError(f"FMPatch requires exactly 4 operators, got {len(self.operators)}")
        object.__setattr__(self, "algorithm", _clamp(self.algorithm, 0, 7))
        object.__setattr__(self, "feedback", _clamp(self.feedback, 0, 7))
        object.__setattr__(self, "ams", _clamp(self.ams, 0, 3))
        object.__setattr__(self, "fms", _clamp(self.fms, 0, 7))
        object.__setattr__(self, "pan", _clamp(self.pan, 0, 3))

    @property
    def carriers(self) -> tuple[bool, bool, bool, bool]:
        return ALGORITHM_CARRIERS[self.algorithm]

    def with_pan(self, pan: int) -> FMPatch:
        return replace(self, pan=_clamp(pan, 0, 3))

    def to_register_writes(
        self,
        channel: int,
        velocity: int = 127,
        pan: int | None = None,
    ) -> list[tuple[int, int, int]]:
        """Encode this patch into hardware (port, register, value) tuples for FM channel 0..5."""
        if not (0 <= channel <= 5):
            raise ValueError(f"FM channel must be 0..5, got {channel}")
        port = 0 if channel < 3 else 1
        ch_reg = channel % 3

        # Velocity scales carrier Total Level cleanly (0..127 -> +40..+0 TL attenuation)
        vel = _clamp(velocity, 0, 127)
        vel_atten = 127 if vel == 0 else round(((127 - vel) / 127.0) * 40.0)
        carriers = self.carriers
        writes: list[tuple[int, int, int]] = []

        # Algorithm & Feedback
        writes.append((port, 0xB0 + ch_reg, ((self.feedback & 0x07) << 3) | (self.algorithm & 0x07)))

        # Stereo Panning + LFO Sensitivity (bit 7 = Left, bit 6 = Right)
        use_pan = self.pan if pan is None else _clamp(pan, 0, 3)
        lr_byte = ((1 if (use_pan & 2) else 0) << 7) | ((1 if (use_pan & 1) else 0) << 6)
        writes.append((port, 0xB4 + ch_reg, lr_byte | ((self.ams & 0x03) << 4) | (self.fms & 0x07)))

        # Per-operator registers in authentic Yamaha slot offsets
        for op_idx, op in enumerate(self.operators):
            slot = OPERATOR_REG_OFFSETS[op_idx] + ch_reg
            tl = _clamp(op.tl + vel_atten, 0, 127) if carriers[op_idx] else op.tl
            writes.append((port, 0x30 + slot, ((op.dt & 0x07) << 4) | (op.mul & 0x0F)))
            writes.append((port, 0x40 + slot, tl & 0x7F))
            writes.append((port, 0x50 + slot, ((op.rs & 0x03) << 6) | (op.ar & 0x1F)))
            writes.append((port, 0x60 + slot, ((op.am & 0x01) << 7) | (op.d1r & 0x1F)))
            writes.append((port, 0x70 + slot, op.d2r & 0x1F))
            writes.append((port, 0x80 + slot, ((op.sl & 0x0F) << 4) | (op.rr & 0x0F)))
            writes.append((port, 0x90 + slot, op.ssg_eg & 0x0F))

        return writes


# Classic Mega Drive / PC-98 4-operator FM Preset Bank
PRESET_PATCHES: tuple[FMPatch, ...] = (
    # 0: Electric Piano (DX7 / Genesis classic tine EP, Alg 4)
    FMPatch(
        name="e_piano",
        algorithm=4,
        feedback=2,
        operators=(
            OperatorParams(mul=14, dt=3, tl=44, rs=1, ar=31, d1r=14, d2r=4, sl=5, rr=7),
            OperatorParams(mul=1, dt=0, tl=14, rs=1, ar=31, d1r=7, d2r=3, sl=3, rr=7),
            OperatorParams(mul=1, dt=5, tl=34, rs=1, ar=31, d1r=10, d2r=2, sl=4, rr=7),
            OperatorParams(mul=1, dt=1, tl=12, rs=1, ar=31, d1r=6, d2r=2, sl=2, rr=7),
        ),
    ),
    # 1: Synth Brass (Punchy 16-bit brass, Alg 4 with feedback)
    FMPatch(
        name="brass",
        algorithm=4,
        feedback=6,
        operators=(
            OperatorParams(mul=1, dt=1, tl=22, rs=1, ar=22, d1r=8, d2r=1, sl=2, rr=7),
            OperatorParams(mul=1, dt=0, tl=12, rs=0, ar=24, d1r=5, d2r=1, sl=2, rr=8),
            OperatorParams(mul=2, dt=5, tl=28, rs=1, ar=20, d1r=9, d2r=1, sl=3, rr=7),
            OperatorParams(mul=1, dt=6, tl=14, rs=0, ar=23, d1r=5, d2r=1, sl=2, rr=8),
        ),
    ),
    # 2: Slap Bass (Iconic Mega Drive punchy FM bass, Alg 2)
    FMPatch(
        name="slap_bass",
        algorithm=2,
        feedback=5,
        operators=(
            OperatorParams(mul=1, dt=0, tl=20, rs=1, ar=31, d1r=14, d2r=2, sl=4, rr=8),
            OperatorParams(mul=2, dt=1, tl=26, rs=1, ar=31, d1r=16, d2r=4, sl=6, rr=8),
            OperatorParams(mul=1, dt=5, tl=18, rs=1, ar=31, d1r=12, d2r=2, sl=3, rr=8),
            OperatorParams(mul=1, dt=0, tl=8, rs=0, ar=31, d1r=8, d2r=3, sl=2, rr=9),
        ),
    ),
    # 3: FM Lead (Bright Mega Drive / PC-98 lead, Alg 4)
    FMPatch(
        name="fm_lead",
        algorithm=4,
        feedback=6,
        operators=(
            OperatorParams(mul=1, dt=2, tl=20, rs=1, ar=31, d1r=10, d2r=1, sl=2, rr=7),
            OperatorParams(mul=1, dt=0, tl=10, rs=0, ar=31, d1r=6, d2r=1, sl=1, rr=8),
            OperatorParams(mul=2, dt=6, tl=26, rs=1, ar=31, d1r=12, d2r=2, sl=3, rr=7),
            OperatorParams(mul=1, dt=5, tl=12, rs=0, ar=31, d1r=6, d2r=1, sl=1, rr=8),
        ),
    ),
    # 4: Strings / Pad (Warm detuned slow-attack strings, Alg 4)
    FMPatch(
        name="strings",
        algorithm=4,
        feedback=5,
        operators=(
            OperatorParams(mul=1, dt=2, tl=28, rs=0, ar=14, d1r=4, d2r=0, sl=1, rr=5),
            OperatorParams(mul=1, dt=1, tl=14, rs=0, ar=13, d1r=3, d2r=0, sl=1, rr=5),
            OperatorParams(mul=2, dt=6, tl=34, rs=0, ar=15, d1r=4, d2r=0, sl=2, rr=5),
            OperatorParams(mul=1, dt=5, tl=16, rs=0, ar=12, d1r=3, d2r=0, sl=1, rr=5),
        ),
    ),
    # 5: Organ (4-drawbar additive organ, Alg 7)
    FMPatch(
        name="organ",
        algorithm=7,
        feedback=3,
        operators=(
            OperatorParams(mul=1, dt=0, tl=14, rs=0, ar=31, d1r=0, d2r=0, sl=0, rr=10),
            OperatorParams(mul=2, dt=1, tl=20, rs=0, ar=31, d1r=0, d2r=0, sl=0, rr=10),
            OperatorParams(mul=3, dt=5, tl=26, rs=0, ar=31, d1r=0, d2r=0, sl=0, rr=10),
            OperatorParams(mul=4, dt=2, tl=30, rs=0, ar=31, d1r=2, d2r=0, sl=1, rr=10),
        ),
    ),
    # 6: Acoustic / Plucked Guitar (Alg 4)
    FMPatch(
        name="guitar",
        algorithm=4,
        feedback=5,
        operators=(
            OperatorParams(mul=2, dt=1, tl=24, rs=1, ar=31, d1r=13, d2r=4, sl=5, rr=7),
            OperatorParams(mul=1, dt=0, tl=10, rs=1, ar=31, d1r=8, d2r=5, sl=4, rr=7),
            OperatorParams(mul=3, dt=5, tl=32, rs=1, ar=31, d1r=15, d2r=6, sl=6, rr=7),
            OperatorParams(mul=1, dt=1, tl=14, rs=1, ar=31, d1r=9, d2r=5, sl=4, rr=7),
        ),
    ),
    # 7: Distortion Guitar (Heavy 4-op serial crunch, Alg 0)
    FMPatch(
        name="dist_guitar",
        algorithm=0,
        feedback=7,
        operators=(
            OperatorParams(mul=1, dt=1, tl=18, rs=1, ar=31, d1r=8, d2r=1, sl=2, rr=8),
            OperatorParams(mul=2, dt=5, tl=22, rs=1, ar=31, d1r=10, d2r=2, sl=3, rr=8),
            OperatorParams(mul=1, dt=2, tl=16, rs=0, ar=31, d1r=7, d2r=1, sl=2, rr=8),
            OperatorParams(mul=1, dt=0, tl=8, rs=0, ar=31, d1r=5, d2r=2, sl=1, rr=9),
        ),
    ),
    # 8: Bell / Chime (Glassy inharmonic FM bell, Alg 5)
    FMPatch(
        name="bell",
        algorithm=5,
        feedback=2,
        operators=(
            OperatorParams(mul=7, dt=2, tl=28, rs=1, ar=31, d1r=12, d2r=4, sl=6, rr=5),
            OperatorParams(mul=1, dt=0, tl=12, rs=1, ar=31, d1r=7, d2r=4, sl=4, rr=4),
            OperatorParams(mul=2, dt=5, tl=20, rs=1, ar=31, d1r=9, d2r=5, sl=5, rr=4),
            OperatorParams(mul=5, dt=1, tl=28, rs=1, ar=31, d1r=11, d2r=6, sl=6, rr=4),
        ),
    ),
    # 9: Flute (Soft woodwind, Alg 4)
    FMPatch(
        name="flute",
        algorithm=4,
        feedback=3,
        operators=(
            OperatorParams(mul=2, dt=0, tl=38, rs=0, ar=20, d1r=6, d2r=0, sl=2, rr=7),
            OperatorParams(mul=1, dt=0, tl=12, rs=0, ar=18, d1r=4, d2r=0, sl=1, rr=7),
            OperatorParams(mul=3, dt=1, tl=48, rs=0, ar=22, d1r=10, d2r=2, sl=4, rr=7),
            OperatorParams(mul=1, dt=5, tl=18, rs=0, ar=19, d1r=4, d2r=0, sl=1, rr=7),
        ),
    ),
    # 10: Harpsichord (Bright plucked baroque timbre, Alg 4)
    FMPatch(
        name="harpsichord",
        algorithm=4,
        feedback=6,
        operators=(
            OperatorParams(mul=3, dt=1, tl=22, rs=1, ar=31, d1r=12, d2r=4, sl=5, rr=8),
            OperatorParams(mul=1, dt=0, tl=12, rs=1, ar=31, d1r=8, d2r=5, sl=4, rr=8),
            OperatorParams(mul=4, dt=5, tl=28, rs=1, ar=31, d1r=14, d2r=5, sl=6, rr=8),
            OperatorParams(mul=2, dt=0, tl=18, rs=1, ar=31, d1r=9, d2r=5, sl=4, rr=8),
        ),
    ),
    # 11: Marimba / Mallet (Percussive wooden mallet, Alg 4)
    FMPatch(
        name="marimba",
        algorithm=4,
        feedback=1,
        operators=(
            OperatorParams(mul=4, dt=0, tl=24, rs=2, ar=31, d1r=18, d2r=8, sl=8, rr=9),
            OperatorParams(mul=1, dt=0, tl=10, rs=1, ar=31, d1r=11, d2r=7, sl=6, rr=8),
            OperatorParams(mul=10, dt=1, tl=38, rs=2, ar=31, d1r=22, d2r=10, sl=9, rr=9),
            OperatorParams(mul=1, dt=5, tl=16, rs=1, ar=31, d1r=12, d2r=7, sl=6, rr=8),
        ),
    ),
    # 12: Sub Bass (Deep solid synth bass, Alg 0)
    FMPatch(
        name="sub_bass",
        algorithm=0,
        feedback=4,
        operators=(
            OperatorParams(mul=1, dt=0, tl=36, rs=0, ar=31, d1r=12, d2r=2, sl=5, rr=8),
            OperatorParams(mul=1, dt=0, tl=32, rs=0, ar=31, d1r=10, d2r=2, sl=4, rr=8),
            OperatorParams(mul=0, dt=0, tl=28, rs=0, ar=31, d1r=8, d2r=1, sl=3, rr=8),
            OperatorParams(mul=0, dt=0, tl=6, rs=0, ar=31, d1r=5, d2r=1, sl=2, rr=9),
        ),
    ),
    # 13: FM Square (Crisp chiptune lead, Alg 4)
    FMPatch(
        name="fm_square",
        algorithm=4,
        feedback=5,
        operators=(
            OperatorParams(mul=2, dt=0, tl=24, rs=0, ar=31, d1r=0, d2r=0, sl=0, rr=10),
            OperatorParams(mul=1, dt=0, tl=10, rs=0, ar=31, d1r=0, d2r=0, sl=0, rr=10),
            OperatorParams(mul=2, dt=1, tl=30, rs=0, ar=31, d1r=4, d2r=0, sl=2, rr=10),
            OperatorParams(mul=1, dt=5, tl=14, rs=0, ar=31, d1r=0, d2r=0, sl=0, rr=10),
        ),
    ),
    # 14: Metallic / Cowbell (Alg 1)
    FMPatch(
        name="metallic",
        algorithm=1,
        feedback=7,
        operators=(
            OperatorParams(mul=7, dt=3, tl=16, rs=1, ar=31, d1r=16, d2r=6, sl=7, rr=9),
            OperatorParams(mul=11, dt=6, tl=20, rs=1, ar=31, d1r=18, d2r=7, sl=8, rr=9),
            OperatorParams(mul=3, dt=1, tl=18, rs=1, ar=31, d1r=14, d2r=6, sl=7, rr=9),
            OperatorParams(mul=1, dt=0, tl=8, rs=1, ar=31, d1r=12, d2r=8, sl=6, rr=9),
        ),
    ),
    # 15: Pure Sine (Clean reference tone, Alg 7 with Op4 carrier only)
    FMPatch(
        name="sine",
        algorithm=7,
        feedback=0,
        operators=(
            OperatorParams(mul=1, dt=0, tl=127, ar=31, d1r=0, d2r=0, sl=0, rr=10),
            OperatorParams(mul=1, dt=0, tl=127, ar=31, d1r=0, d2r=0, sl=0, rr=10),
            OperatorParams(mul=1, dt=0, tl=127, ar=31, d1r=0, d2r=0, sl=0, rr=10),
            OperatorParams(mul=1, dt=0, tl=6, ar=31, d1r=0, d2r=0, sl=0, rr=10),
        ),
    ),
)

_PRESETS_BY_NAME: dict[str, FMPatch] = {p.name.lower(): p for p in PRESET_PATCHES}


def get_patch(ref: int | str | FMPatch, custom_patches: dict[int, FMPatch] | None = None) -> FMPatch:
    """Resolve a patch by FMPatch instance, preset/custom integer index, or name."""
    if isinstance(ref, FMPatch):
        return ref
    if isinstance(ref, int):
        if custom_patches and ref in custom_patches:
            return custom_patches[ref]
        if 0 <= ref < len(PRESET_PATCHES):
            return PRESET_PATCHES[ref]
        raise KeyError(f"Unknown patch index: {ref} (available presets: 0..{len(PRESET_PATCHES) - 1})")
    key = ref.strip().lower()
    if key.isdigit():
        return get_patch(int(key), custom_patches=custom_patches)
    if custom_patches:
        for p in custom_patches.values():
            if p.name.lower() == key:
                return p
    if key in _PRESETS_BY_NAME:
        return _PRESETS_BY_NAME[key]
    raise KeyError(f"Unknown patch name: {ref!r}")
