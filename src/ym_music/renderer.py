"""Offline Song / VGM audio renderer and safe WAV exporter."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from ym_music.chips.ym2608 import YM2608
from ym_music.chips.ym2612 import YM2612
from ym_music.song import Song
from ym_music.theory import YM2608_CLOCK, YM2612_CLOCK_NTSC
from ym_music.vgm import VGM_SAMPLE_RATE, VGMFile, export_vgm, parse_vgm


def render_vgm(
    vgm: VGMFile | bytes,
    sample_rate: int = 44100,
    loops: int = 1,
    dac_9bit: bool = True,
    ladder_effect: bool = False,
) -> np.ndarray:
    """Render a VGM/VGZ file through authentic YM2612 / YM2608 emulators to stereo float32."""
    parsed = parse_vgm(vgm) if isinstance(vgm, (bytes, bytearray)) else vgm
    loops = max(1, int(loops))

    ym2612: YM2612 | None = None
    ym2608: YM2608 | None = None

    if parsed.ym2612_clock > 0:
        ym2612 = YM2612(
            clock=parsed.ym2612_clock,
            sample_rate=sample_rate,
            dac_9bit=dac_9bit,
            ladder_effect=ladder_effect,
        )
    if parsed.ym2608_clock > 0:
        ym2608 = YM2608(
            clock=parsed.ym2608_clock,
            sample_rate=sample_rate,
            sch_enabled_default=False,  # Let VGM's 0x29 write control 6-ch mode faithfully
        )
    if ym2612 is None and ym2608 is None:
        ym2612 = YM2612(clock=YM2612_CLOCK_NTSC, sample_rate=sample_rate, dac_9bit=dac_9bit)

    pcm_bank = parsed.pcm_bank
    pcm_pos = 0
    chunks: list[np.ndarray] = []

    rate_scale = sample_rate / float(VGM_SAMPLE_RATE)
    sample_accum = 0.0

    def is_dac_or_wait(cmd_idx: int) -> bool:
        c = cmds[cmd_idx]
        if c.kind in ("wait", "dac_seek", "dac_write"):
            return True
        if c.kind == "ym2612" and c.port == 0 and c.reg == 0x2A:
            return True
        return False

    cmds = parsed.commands
    loop_idx = parsed.loop_command_index
    remaining_loops = loops
    idx = 0
    n_cmds = len(cmds)

    while idx < n_cmds:
        if is_dac_or_wait(idx):
            # Coalesce contiguous wait / DAC PCM commands so FM renders in one fast vectorized block!
            dac_segments: list[tuple[int, int, int]] = []  # (start_out_idx, end_out_idx, dac_byte)
            rel_out = 0
            cur_dac_byte = ym2612.dac_sample if ym2612 is not None else 0x80

            while idx < n_cmds and is_dac_or_wait(idx):
                c = cmds[idx]
                idx += 1
                ticks = 0
                if c.kind == "wait":
                    ticks = c.samples
                elif c.kind == "dac_seek":
                    pcm_pos = c.offset
                elif c.kind == "dac_write":
                    if pcm_pos < len(pcm_bank):
                        cur_dac_byte = pcm_bank[pcm_pos]
                        pcm_pos += 1
                    ticks = c.samples
                elif c.kind == "ym2612" and c.port == 0 and c.reg == 0x2A:
                    cur_dac_byte = c.val

                if ticks > 0:
                    sample_accum += ticks * rate_scale
                    step_n = int(sample_accum)
                    if step_n > 0:
                        sample_accum -= step_n
                        if ym2612 is not None and ym2612.dac_enabled:
                            dac_segments.append((rel_out, rel_out + step_n, cur_dac_byte))
                        rel_out += step_n

            if ym2612 is not None:
                ym2612.dac_sample = cur_dac_byte

            if rel_out > 0:
                buf = np.zeros((rel_out, 2), dtype=np.float32)
                if ym2612 is not None:
                    # Render FM channels 1..5 (or 1..6 if DAC off) in one vectorized call
                    buf += ym2612.fm.render_stereo(rel_out, skip_ch6=ym2612.dac_enabled, channel_gain=0.22)
                    if ym2612.dac_enabled and dac_segments:
                        ch6 = ym2612.fm.channels[5]
                        if ch6.pan_left or ch6.pan_right:
                            dac_wave = np.empty(rel_out, dtype=np.float32)
                            for s0, s1, bval in dac_segments:
                                dac_wave[s0:s1] = ((bval - 128) / 128.0) * 0.28
                            if ch6.pan_left:
                                buf[:, 0] += dac_wave
                            if ch6.pan_right:
                                buf[:, 1] += dac_wave
                if ym2608 is not None:
                    buf += ym2608.render_stereo(rel_out)
                chunks.append(buf)
            continue

        c = cmds[idx]
        idx += 1
        if c.kind == "ym2612":
            if ym2612 is None:
                ym2612 = YM2612(clock=YM2612_CLOCK_NTSC, sample_rate=sample_rate, dac_9bit=dac_9bit)
            ym2612.write_register(c.port, c.reg, c.val)
        elif c.kind == "ym2608":
            if ym2608 is None:
                ym2608 = YM2608(clock=YM2608_CLOCK, sample_rate=sample_rate)
            ym2608.write_register(c.port, c.reg, c.val)
        elif c.kind == "end":
            remaining_loops -= 1
            if remaining_loops > 0 and loop_idx is not None:
                idx = loop_idx
            else:
                break

    if not chunks:
        return np.zeros((0, 2), dtype=np.float32)
    return np.clip(np.concatenate(chunks, axis=0), -1.0, 1.0).astype(np.float32)


def render_song(
    song: Song,
    sample_rate: int = 44100,
    loops: int = 1,
    tail_seconds: float = 0.45,
    dac_9bit: bool = True,
    ladder_effect: bool = False,
) -> np.ndarray:
    """Compile a Song to a VGM stream and render stereo float32 audio through the chip emulator."""
    vgm_bytes = export_vgm(song, compress=False, tail_seconds=tail_seconds)
    return render_vgm(
        vgm_bytes,
        sample_rate=sample_rate,
        loops=loops,
        dac_9bit=dac_9bit,
        ladder_effect=ladder_effect,
    )


def write_wav(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int = 44100,
    normalize: bool = True,
    peak_target: float = 0.92,
) -> Path:
    """Write mono or stereo float audio cleanly to 16-bit signed PCM WAV.

    Safely handles empty or silent buffers without division-by-zero or clipping bugs.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        channels = 1
    elif arr.ndim == 2 and arr.shape[1] in (1, 2):
        channels = arr.shape[1]
    else:
        raise ValueError(f"Expected 1D mono or 2D (N, 1|2) audio array, got shape {arr.shape}")

    if arr.size > 0:
        peak = float(np.max(np.abs(arr)))
        if normalize and peak > 1e-9:
            arr = arr * (peak_target / peak)
        elif peak > 1.0:
            arr = np.clip(arr, -1.0, 1.0)
        pcm = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    else:
        pcm = np.zeros((0, channels) if channels > 1 else (0,), dtype="<i2")

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())

    return out_path
