"""VGM / VGZ (v1.61) compiler, exporter, and parser for YM2612 & YM2608."""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from ym_music.chips.rhythm import _build_drum_samples
from ym_music.patches import FMPatch
from ym_music.song import ChannelKind, ChipType, NoteEvent, Song, Track
from ym_music.theory import freq_to_opn_fnum_block, freq_to_ssg_period, midi_to_freq

VGM_SAMPLE_RATE = 44100
VGM_VERSION_161 = 0x00000161
VGM_HEADER_SIZE = 0x100  # 256-byte header (data offset = 0xCC relative to 0x34)

# Standard DAC drum playback sample step: 44100 / 4 = 11025 Hz (uses compact 0x84 commands)
_DAC_SAMPLE_DIV = 4
_DAC_RATE = VGM_SAMPLE_RATE // _DAC_SAMPLE_DIV


@dataclass
class GD3Tag:
    """GD3 metadata tag embedded at the end of a VGM file."""

    track_name_en: str = ""
    track_name_jp: str = ""
    game_name_en: str = ""
    game_name_jp: str = ""
    system_name_en: str = ""
    system_name_jp: str = ""
    author_en: str = ""
    author_jp: str = ""
    release_date: str = ""
    converter: str = "ym-music"
    notes: str = ""

    def to_bytes(self) -> bytes:
        fields = (
            self.track_name_en,
            self.track_name_jp,
            self.game_name_en,
            self.game_name_jp,
            self.system_name_en,
            self.system_name_jp,
            self.author_en,
            self.author_jp,
            self.release_date,
            self.converter,
            self.notes,
        )
        payload = b"".join(s.encode("utf-16le") + b"\x00\x00" for s in fields)
        return b"Gd3 " + struct.pack("<II", 0x00000100, len(payload)) + payload

    @classmethod
    def from_bytes(cls, data: bytes) -> GD3Tag:
        if len(data) < 12 or data[:4] != b"Gd3 ":
            raise ValueError("Invalid GD3 tag magic")
        _ver, length = struct.unpack_from("<II", data, 4)
        payload = data[12 : 12 + length]
        # Split UTF-16LE null-terminated strings cleanly
        parts: list[str] = []
        pos = 0
        while len(parts) < 11 and pos + 1 < len(payload):
            end = pos
            while end + 1 < len(payload) and not (payload[end] == 0 and payload[end + 1] == 0):
                end += 2
            parts.append(payload[pos:end].decode("utf-16le", errors="replace"))
            pos = end + 2
        while len(parts) < 11:
            parts.append("")
        return cls(*parts[:11])


@dataclass
class VGMCommand:
    """Decoded VGM stream command."""

    kind: Literal["ym2612", "ym2608", "wait", "dac_seek", "dac_write", "end"]
    port: int = 0
    reg: int = 0
    val: int = 0
    samples: int = 0
    offset: int = 0


@dataclass
class VGMFile:
    """Parsed VGM/VGZ file representation."""

    version: int
    ym2612_clock: int
    ym2608_clock: int
    total_samples: int
    loop_samples: int
    loop_command_index: int | None
    rate: int
    pcm_bank: bytes
    commands: list[VGMCommand]
    gd3: GD3Tag | None = None


def _build_dac_pcm_bank() -> tuple[bytes, list[tuple[int, int]]]:
    """Build 8-bit unsigned PCM drum bank for YM2612 Channel 6 DAC playback."""
    drums = _build_drum_samples(_DAC_RATE)
    bank = bytearray()
    ranges: list[tuple[int, int]] = []
    for buf in drums:
        start = len(bank)
        # Convert [-1, 1] float to unsigned 8-bit PCM (0x80 = silence)
        u8 = np.clip(np.round((buf * 120.0) + 128.0), 0, 255).astype(np.uint8)
        bank.extend(u8.tobytes())
        ranges.append((start, len(u8)))
    return (bytes(bank), ranges)


def _encode_wait(samples: int) -> bytes:
    """Encode a wait of `samples` 44.1 kHz ticks using optimal VGM wait commands."""
    out = bytearray()
    rem = int(samples)
    while rem > 0:
        if rem <= 16:
            out.append(0x70 + (rem - 1))
            rem = 0
        elif rem == 735:
            out.append(0x62)
            rem = 0
        elif rem == 882:
            out.append(0x63)
            rem = 0
        elif rem <= 65535:
            out.extend(struct.pack("<BH", 0x61, rem))
            rem = 0
        else:
            out.extend(struct.pack("<BH", 0x61, 65535))
            rem -= 65535
    return bytes(out)


def _write_chip_cmd(chip: ChipType, port: int, reg: int, val: int) -> bytes:
    if chip == ChipType.YM2612:
        cmd = 0x52 if (port & 1) == 0 else 0x53
    else:
        cmd = 0x56 if (port & 1) == 0 else 0x57
    return bytes((cmd, reg & 0xFF, val & 0xFF))


@dataclass(order=True)
class _ScheduledOp:
    sample: int
    order: int
    kind: str = field(compare=False)  # "reg", "dac_seek", "dac_step"
    data: tuple[int, ...] = field(compare=False)


def _compile_fm_track(
    song: Song,
    track: Track,
    ops: list[_ScheduledOp],
    seq_counter: list[int],
) -> None:
    ch = max(0, min(5, track.channel_index))
    port = 0 if ch < 3 else 1
    ch_reg = ch % 3
    ch_key_code = ch if ch < 3 else (ch + 1)
    clock = song.effective_clock

    def emit_reg(sample: int, p: int, r: int, v: int, prio: int = 10) -> None:
        seq_counter[0] += 1
        ops.append(_ScheduledOp(sample, prio * 1_000_000 + seq_counter[0], "reg", (p, r, v)))

    current_patch: FMPatch | None = None
    last_vel: int = -1
    last_pan: int = -1

    # Initial patch setup at sample 0
    base_patch = song.resolve_patch(track.patch)
    for p, r, v in base_patch.to_register_writes(ch, velocity=track.volume, pan=track.pan):
        emit_reg(0, p, r, v, prio=2)
    current_patch = base_patch
    last_vel = track.volume
    last_pan = track.pan

    sorted_events = sorted(track.events, key=lambda e: e.start)
    for ev_idx, ev in enumerate(sorted_events):
        start_sample = int(round(song.beat_to_seconds(ev.start) * VGM_SAMPLE_RATE))
        end_beat = ev.start + ev.duration * ev.gate
        # Clamp key-off slightly before next note on the same channel so retrigger is crisp
        if ev_idx + 1 < len(sorted_events):
            next_ev = sorted_events[ev_idx + 1]
            if not next_ev.tie_from_prev and end_beat >= next_ev.start:
                end_beat = max(ev.start + 0.01, next_ev.start - 0.005)
        off_sample = int(round(song.beat_to_seconds(end_beat) * VGM_SAMPLE_RATE))
        if off_sample <= start_sample:
            off_sample = start_sample + 44  # minimum ~1 ms key-on pulse

        # Ensure previous note is keyed off before loading new patch / frequency (unless tied)
        if not ev.tie_from_prev:
            emit_reg(start_sample, 0, 0x28, ch_key_code, prio=5)

        ev_patch = song.resolve_patch(ev.patch) if ev.patch is not None else current_patch
        eff_vel = max(1, min(127, round(ev.velocity * (track.volume / 127.0))))
        eff_pan = ev.pan if ev.pan is not None else track.pan

        if ev_patch != current_patch or eff_vel != last_vel or eff_pan != last_pan:
            for p, r, v in ev_patch.to_register_writes(ch, velocity=eff_vel, pan=eff_pan):
                emit_reg(start_sample, p, r, v, prio=6)
            current_patch = ev_patch
            last_vel = eff_vel
            last_pan = eff_pan

        midi_pitch = ev.pitch + (ev.detune_cents / 100.0)
        freq = midi_to_freq(midi_pitch, a4=song.a4_hz)
        fnum, block = freq_to_opn_fnum_block(freq, clock=clock)
        # Hardware requirement: 0xA4+ch MUST precede 0xA0+ch
        emit_reg(start_sample, port, 0xA4 + ch_reg, ((block & 0x07) << 3) | ((fnum >> 8) & 0x07), prio=7)
        emit_reg(start_sample, port, 0xA0 + ch_reg, fnum & 0xFF, prio=8)

        if not ev.tie_from_prev:
            emit_reg(start_sample, 0, 0x28, 0xF0 | ch_key_code, prio=9)

        # Schedule Key Off unless the following event ties smoothly from this one
        next_is_tie = (ev_idx + 1 < len(sorted_events)) and sorted_events[ev_idx + 1].tie_from_prev
        if not next_is_tie:
            emit_reg(off_sample, 0, 0x28, ch_key_code, prio=4)


def _compile_ssg_tracks(
    song: Song,
    ssg_tracks: list[Track],
    ops: list[_ScheduledOp],
    seq_counter: list[int],
) -> None:
    """Compile up to 3 YM2608 SSG tracks with shared mixer register 0x07 management."""
    clock = song.effective_clock
    # Track per-channel active state to maintain the shared 0x07 mixer byte accurately
    timeline: list[tuple[int, int, str, Track, NoteEvent]] = []
    for trk in ssg_tracks:
        ch = max(0, min(2, trk.channel_index))
        sorted_evs = sorted(trk.events, key=lambda e: e.start)
        for idx, ev in enumerate(sorted_evs):
            s_on = int(round(song.beat_to_seconds(ev.start) * VGM_SAMPLE_RATE))
            end_beat = ev.start + ev.duration * ev.gate
            if idx + 1 < len(sorted_evs) and not sorted_evs[idx + 1].tie_from_prev:
                if end_beat >= sorted_evs[idx + 1].start:
                    end_beat = max(ev.start + 0.01, sorted_evs[idx + 1].start - 0.005)
            s_off = max(s_on + 44, int(round(song.beat_to_seconds(end_beat) * VGM_SAMPLE_RATE)))
            timeline.append((s_on, 1, "on", trk, ev))
            next_tie = (idx + 1 < len(sorted_evs)) and sorted_evs[idx + 1].tie_from_prev
            if not next_tie:
                timeline.append((s_off, 0, "off", trk, ev))

    timeline.sort(key=lambda item: (item[0], item[1]))
    mixer = 0x3F  # All tone & noise muted initially (active-low bits)

    def emit(sample: int, reg: int, val: int, prio: int = 10) -> None:
        seq_counter[0] += 1
        ops.append(_ScheduledOp(sample, prio * 1_000_000 + seq_counter[0], "reg", (0, reg, val)))

    emit(0, 0x07, mixer, prio=2)

    for sample, _ord, action, trk, ev in timeline:
        ch = max(0, min(2, trk.channel_index))
        if action == "off":
            emit(sample, 0x08 + ch, 0x00, prio=4)
            mixer |= (1 << ch) | (1 << (3 + ch))
            emit(sample, 0x07, mixer, prio=4)
            continue

        midi_pitch = ev.pitch + (ev.detune_cents / 100.0)
        freq = midi_to_freq(midi_pitch, a4=song.a4_hz)
        tp = freq_to_ssg_period(freq, clock=clock)
        emit(sample, ch * 2, tp & 0xFF, prio=7)
        emit(sample, ch * 2 + 1, (tp >> 8) & 0x0F, prio=7)

        if ev.ssg_tone:
            mixer &= ~(1 << ch)
        else:
            mixer |= 1 << ch

        if ev.ssg_noise:
            mixer &= ~(1 << (3 + ch))
            if ev.ssg_noise_period is not None:
                emit(sample, 0x06, ev.ssg_noise_period & 0x1F, prio=7)
        else:
            mixer |= 1 << (3 + ch)

        emit(sample, 0x07, mixer, prio=8)

        if ev.ssg_env_shape is not None:
            ep = ev.ssg_env_period if ev.ssg_env_period is not None else 0x0400
            emit(sample, 0x0B, ep & 0xFF, prio=8)
            emit(sample, 0x0C, (ep >> 8) & 0xFF, prio=8)
            emit(sample, 0x0D, ev.ssg_env_shape & 0x0F, prio=8)
            emit(sample, 0x08 + ch, 0x10, prio=9)
        else:
            eff_vol = max(1, min(15, round((ev.velocity / 127.0) * (trk.volume / 127.0) * 15.0)))
            emit(sample, 0x08 + ch, eff_vol, prio=9)


def _compile_rhythm_track(
    song: Song,
    track: Track,
    ops: list[_ScheduledOp],
    seq_counter: list[int],
) -> None:
    """Compile YM2608 RSS 6-channel Rhythm track (Port 0 regs 0x10..0x1D)."""

    def emit(sample: int, reg: int, val: int, prio: int = 10) -> None:
        seq_counter[0] += 1
        ops.append(_ScheduledOp(sample, prio * 1_000_000 + seq_counter[0], "reg", (0, reg, val)))

    master_tl = max(0, min(63, round((track.volume / 127.0) * 63.0)))
    emit(0, 0x11, master_tl, prio=2)
    lr = ((1 if (track.pan & 2) else 0) << 7) | ((1 if (track.pan & 1) else 0) << 6)
    for i in range(6):
        emit(0, 0x18 + i, lr | 0x1F, prio=2)

    # Group simultaneous hits at the same sample into one 0x10 mask write
    by_sample: dict[int, list[NoteEvent]] = {}
    for ev in track.events:
        s = int(round(song.beat_to_seconds(ev.start) * VGM_SAMPLE_RATE))
        by_sample.setdefault(s, []).append(ev)

    for sample in sorted(by_sample.keys()):
        mask = 0
        for ev in by_sample[sample]:
            inst = ev.pitch % 6
            mask |= 1 << inst
            pan = ev.pan if ev.pan is not None else track.pan
            pan_bits = ((1 if (pan & 2) else 0) << 7) | ((1 if (pan & 1) else 0) << 6)
            lvl = max(1, min(31, round((ev.velocity / 127.0) * 31.0)))
            emit(sample, 0x18 + inst, pan_bits | lvl, prio=7)
        emit(sample, 0x10, mask & 0x3F, prio=9)


def _compile_dac_track(
    song: Song,
    track: Track,
    ops: list[_ScheduledOp],
    seq_counter: list[int],
    pcm_ranges: list[tuple[int, int]],
) -> None:
    """Compile YM2612 Channel 6 DAC percussion track using VGM PCM data bank + 0x8n streaming."""

    def emit(sample: int, kind: str, data: tuple[int, ...], prio: int = 10) -> None:
        seq_counter[0] += 1
        ops.append(_ScheduledOp(sample, prio * 1_000_000 + seq_counter[0], kind, data))

    # Enable DAC mode (Port 0 0x2B = 0x80) and pan Ch6 (Port 1 0xB6)
    emit(0, "reg", (0, 0x2B, 0x80), prio=2)
    pan_bits = ((1 if (track.pan & 2) else 0) << 7) | ((1 if (track.pan & 1) else 0) << 6)
    emit(0, "reg", (1, 0xB6, pan_bits), prio=2)

    sorted_evs = sorted(track.events, key=lambda e: e.start)
    for idx, ev in enumerate(sorted_evs):
        start_sample = int(round(song.beat_to_seconds(ev.start) * VGM_SAMPLE_RATE))
        next_start = (
            int(round(song.beat_to_seconds(sorted_evs[idx + 1].start) * VGM_SAMPLE_RATE))
            if idx + 1 < len(sorted_evs)
            else None
        )
        inst = ev.pitch % len(pcm_ranges)
        offset, length = pcm_ranges[inst]
        emit(start_sample, "dac_seek", (offset,), prio=7)
        for i in range(length):
            t = start_sample + i * _DAC_SAMPLE_DIV
            if next_start is not None and t >= next_start:
                break
            emit(t, "dac_step", (), prio=8)


def _has_track_polyphony(song: Song) -> bool:
    for trk in song.tracks:
        if trk.channel_kind not in (ChannelKind.FM, ChannelKind.SSG):
            continue
        evs = sorted(trk.events, key=lambda e: e.start)
        for a, b in zip(evs, evs[1:]):
            if b.start < a.start + a.duration * a.gate - 0.02 and not b.tie_from_prev:
                return True
    return False


def export_vgm(
    song: Song,
    path: str | Path | None = None,
    compress: bool | None = None,
    tail_seconds: float = 0.45,
) -> bytes:
    """Compile a Song to a spec-compliant VGM v1.61 binary (or gzipped VGZ).

    If `path` is provided, writes the output file and returns the written bytes.
    """
    if _has_track_polyphony(song):
        from ym_music.staff.processor import split_polyphony_to_channels

        song = split_polyphony_to_channels(song)
    else:
        song.sort_events()
    ops: list[_ScheduledOp] = []
    seq_counter = [0]

    has_dac = song.chip == ChipType.YM2612 and any(
        t.channel_kind == ChannelKind.DAC and t.events for t in song.tracks
    )
    pcm_bank = b""
    pcm_ranges: list[tuple[int, int]] = []
    if has_dac:
        pcm_bank, pcm_ranges = _build_dac_pcm_bank()

    # Chip initialization writes
    if song.chip == ChipType.YM2608:
        # Unlock YM2608 6-channel FM mode (Port 0, reg 0x29 = 0x80)
        seq_counter[0] += 1
        ops.append(_ScheduledOp(0, 1_000_000 + seq_counter[0], "reg", (0, 0x29, 0x80)))
    else:
        # Ensure YM2612 DAC off unless a DAC track enables it
        seq_counter[0] += 1
        ops.append(_ScheduledOp(0, 1_000_000 + seq_counter[0], "reg", (0, 0x2B, 0x00)))

    ssg_tracks: list[Track] = []
    for trk in song.tracks:
        if not trk.events:
            continue
        if trk.channel_kind == ChannelKind.FM:
            # Skip FM ch6 if YM2612 DAC owns ch6
            if has_dac and trk.channel_index == 5:
                continue
            _compile_fm_track(song, trk, ops, seq_counter)
        elif trk.channel_kind == ChannelKind.SSG and song.chip == ChipType.YM2608:
            ssg_tracks.append(trk)
        elif trk.channel_kind == ChannelKind.RHYTHM and song.chip == ChipType.YM2608:
            _compile_rhythm_track(song, trk, ops, seq_counter)
        elif trk.channel_kind == ChannelKind.DAC and song.chip == ChipType.YM2612:
            _compile_dac_track(song, trk, ops, seq_counter, pcm_ranges)

    if ssg_tracks:
        _compile_ssg_tracks(song, ssg_tracks, ops, seq_counter)

    ops.sort()

    # Total song duration in 44.1 kHz samples (add release tail when non-looping)
    song_end_samples = int(round(song.total_seconds() * VGM_SAMPLE_RATE))
    if song.loop_beat is None:
        total_samples = max(song_end_samples + int(round(tail_seconds * VGM_SAMPLE_RATE)), 1)
    else:
        total_samples = max(song_end_samples, 1)

    loop_sample = (
        int(round(song.beat_to_seconds(song.loop_beat) * VGM_SAMPLE_RATE))
        if song.loop_beat is not None
        else None
    )

    stream = bytearray()
    # Emit YM2612 PCM data block at the start of the VGM stream if used
    if has_dac and pcm_bank:
        stream.extend(b"\x67\x66\x00")
        stream.extend(struct.pack("<I", len(pcm_bank)))
        stream.extend(pcm_bank)

    loop_stream_offset: int | None = None
    cur_sample = 0

    def advance_to(target_sample: int) -> None:
        nonlocal cur_sample, loop_stream_offset
        if loop_sample is not None and loop_stream_offset is None:
            if cur_sample <= loop_sample <= target_sample:
                if loop_sample > cur_sample:
                    stream.extend(_encode_wait(loop_sample - cur_sample))
                    cur_sample = loop_sample
                loop_stream_offset = len(stream)
        if target_sample > cur_sample:
            stream.extend(_encode_wait(target_sample - cur_sample))
            cur_sample = target_sample

    i = 0
    n_ops = len(ops)
    while i < n_ops:
        op = ops[i]
        advance_to(op.sample)
        if op.kind == "reg":
            p, r, v = op.data
            stream.extend(_write_chip_cmd(song.chip, p, r, v))
            i += 1
        elif op.kind == "dac_seek":
            stream.extend(struct.pack("<BI", 0xE0, op.data[0]))
            i += 1
        elif op.kind == "dac_step":
            # Fuse 0x80 + short wait up to 15 samples into single 0x8n command when safe
            next_sample = ops[i + 1].sample if (i + 1 < n_ops) else total_samples
            delta = next_sample - cur_sample
            crosses_loop = (
                loop_sample is not None
                and loop_stream_offset is None
                and cur_sample < loop_sample <= next_sample
            )
            if 0 <= delta <= 15 and not crosses_loop:
                stream.append(0x80 | delta)
                cur_sample += delta
            else:
                stream.append(0x80)
            i += 1
        else:
            i += 1

    advance_to(total_samples)
    stream.append(0x66)  # End of sound data

    # Build GD3 metadata tag
    system_en = (
        "Sega Mega Drive / Genesis"
        if song.chip == ChipType.YM2612
        else "NEC PC-9801"
    )
    gd3 = GD3Tag(
        track_name_en=song.title,
        system_name_en=system_en,
        author_en=song.author,
        converter="ym-music 0.2.0",
        notes=song.notes_text or f"A4={song.a4_hz:g}Hz",
    ).to_bytes()

    # Assemble 256-byte VGM v1.61 header
    header = bytearray(VGM_HEADER_SIZE)
    header[0x00:0x04] = b"Vgm "
    total_file_size = VGM_HEADER_SIZE + len(stream) + len(gd3)
    struct.pack_into("<I", header, 0x04, total_file_size - 0x04)  # EoF offset
    struct.pack_into("<I", header, 0x08, VGM_VERSION_161)
    gd3_abs = VGM_HEADER_SIZE + len(stream)
    struct.pack_into("<I", header, 0x14, gd3_abs - 0x14)          # GD3 offset
    struct.pack_into("<I", header, 0x18, cur_sample)              # Total samples

    if loop_stream_offset is not None and loop_sample is not None:
        loop_abs = VGM_HEADER_SIZE + loop_stream_offset
        struct.pack_into("<I", header, 0x1C, loop_abs - 0x1C)
        struct.pack_into("<I", header, 0x20, max(0, cur_sample - loop_sample))

    struct.pack_into("<I", header, 0x24, 60)  # NTSC 60 Hz rate

    if song.chip == ChipType.YM2612:
        struct.pack_into("<I", header, 0x2C, song.effective_clock)
    else:
        struct.pack_into("<I", header, 0x48, song.effective_clock)

    struct.pack_into("<I", header, 0x34, VGM_HEADER_SIZE - 0x34)  # Data offset (0xCC)

    raw = bytes(header) + bytes(stream) + gd3
    should_compress = compress if compress is not None else (
        path is not None and str(path).lower().endswith(".vgz")
    )
    output = gzip.compress(raw, compresslevel=9) if should_compress else raw

    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(output)
    return output


def parse_vgm(data: bytes) -> VGMFile:
    """Parse raw .vgm or gzipped .vgz bytes into a structured VGMFile."""
    if len(data) >= 2 and data[0] == 0x1F and data[1] == 0x8B:
        data = gzip.decompress(data)
    if len(data) < 0x40 or data[0:4] != b"Vgm ":
        raise ValueError("Invalid VGM file header (missing 'Vgm ' magic)")

    version = struct.unpack_from("<I", data, 0x08)[0]
    gd3_rel = struct.unpack_from("<I", data, 0x14)[0]
    total_samples = struct.unpack_from("<I", data, 0x18)[0]
    loop_rel = struct.unpack_from("<I", data, 0x1C)[0]
    loop_samples = struct.unpack_from("<I", data, 0x20)[0]
    rate = struct.unpack_from("<I", data, 0x24)[0]
    ym2612_clock = struct.unpack_from("<I", data, 0x2C)[0]

    data_offset = 0x40
    if version >= 0x150 and len(data) >= 0x38:
        rel_data = struct.unpack_from("<I", data, 0x34)[0]
        if rel_data > 0:
            data_offset = 0x34 + rel_data

    ym2608_clock = 0
    if version >= 0x151 and len(data) >= 0x4C and data_offset >= 0x4C:
        ym2608_clock = struct.unpack_from("<I", data, 0x48)[0]

    gd3: GD3Tag | None = None
    if gd3_rel > 0:
        gd3_pos = 0x14 + gd3_rel
        if gd3_pos + 12 <= len(data):
            gd3 = GD3Tag.from_bytes(data[gd3_pos:])

    loop_abs = (0x1C + loop_rel) if loop_rel > 0 else None

    pcm_bank = bytearray()
    commands: list[VGMCommand] = []
    loop_cmd_index: int | None = None
    pos = data_offset
    end_limit = (0x14 + gd3_rel) if gd3_rel > 0 else len(data)

    while pos < end_limit:
        if loop_abs is not None and loop_cmd_index is None and pos >= loop_abs:
            loop_cmd_index = len(commands)

        cmd = data[pos]
        pos += 1

        if cmd == 0x52 and pos + 1 < end_limit:
            commands.append(VGMCommand("ym2612", port=0, reg=data[pos], val=data[pos + 1]))
            pos += 2
        elif cmd == 0x53 and pos + 1 < end_limit:
            commands.append(VGMCommand("ym2612", port=1, reg=data[pos], val=data[pos + 1]))
            pos += 2
        elif cmd == 0x56 and pos + 1 < end_limit:
            commands.append(VGMCommand("ym2608", port=0, reg=data[pos], val=data[pos + 1]))
            pos += 2
        elif cmd == 0x57 and pos + 1 < end_limit:
            commands.append(VGMCommand("ym2608", port=1, reg=data[pos], val=data[pos + 1]))
            pos += 2
        elif cmd == 0x61 and pos + 1 < end_limit:
            n = struct.unpack_from("<H", data, pos)[0]
            commands.append(VGMCommand("wait", samples=n))
            pos += 2
        elif cmd == 0x62:
            commands.append(VGMCommand("wait", samples=735))
        elif cmd == 0x63:
            commands.append(VGMCommand("wait", samples=882))
        elif 0x70 <= cmd <= 0x7F:
            commands.append(VGMCommand("wait", samples=(cmd & 0x0F) + 1))
        elif 0x80 <= cmd <= 0x8F:
            commands.append(VGMCommand("dac_write", samples=cmd & 0x0F))
        elif cmd == 0xE0 and pos + 3 < end_limit:
            off = struct.unpack_from("<I", data, pos)[0]
            commands.append(VGMCommand("dac_seek", offset=off))
            pos += 4
        elif cmd == 0x67 and pos + 5 < end_limit:
            # Data block: 0x67 0x66 tt <uint32 size> <data>
            if data[pos] != 0x66:
                raise ValueError(f"Malformed VGM data block at offset {pos - 1}")
            block_type = data[pos + 1]
            block_size = struct.unpack_from("<I", data, pos + 2)[0]
            pos += 6
            block_data = data[pos : pos + block_size]
            if block_type == 0x00:
                pcm_bank.extend(block_data)
            pos += block_size
        elif cmd == 0x66:
            commands.append(VGMCommand("end"))
            break
        else:
            # Skip known fixed-size non-YM commands safely if encountered in external VGMs
            if cmd in (0x4F, 0x50):
                pos += 1
            elif 0x51 <= cmd <= 0x5F or (0xA0 <= cmd <= 0xBF):
                pos += 2
            elif 0xC0 <= cmd <= 0xDF:
                pos += 3
            elif 0xE1 <= cmd <= 0xFF:
                pos += 4
            else:
                break

    return VGMFile(
        version=version,
        ym2612_clock=ym2612_clock,
        ym2608_clock=ym2608_clock,
        total_samples=total_samples,
        loop_samples=loop_samples,
        loop_command_index=loop_cmd_index,
        rate=rate,
        pcm_bank=bytes(pcm_bank),
        commands=commands,
        gd3=gd3,
    )


def load_vgm(path: str | Path) -> VGMFile:
    """Load and parse a .vgm or .vgz file from disk."""
    return parse_vgm(Path(path).read_bytes())
