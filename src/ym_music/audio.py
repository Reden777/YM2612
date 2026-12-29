"""Real-time low-latency polyphonic YM2612/YM2608 audio engine via sounddevice.

Fixes all real-time playback defects from the legacy speaker.py:
- Streams native stereo float32 directly to sounddevice.OutputStream (no int16/float32 mismatch)
- Persistent chip operators preserve continuous phase & envelope state across audio blocks
- Lock-free command queue ensures zero clicks, dropouts, or overlapping Sound objects
"""

from __future__ import annotations

import queue
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ym_music.chips.ym2608 import YM2608
from ym_music.chips.ym2612 import YM2612
from ym_music.patches import FMPatch, get_patch
from ym_music.song import ChannelKind, ChipType, NoteEvent, Song, Track
from ym_music.theory import YM2608_CLOCK, YM2612_CLOCK_NTSC, midi_to_freq
from ym_music.vgm import VGM_SAMPLE_RATE, VGMFile, export_vgm, parse_vgm


@dataclass
class _VoiceSlot:
    channel: int
    midi: int | None = None
    active: bool = False
    started_seq: int = 0
    released_seq: int = 0


@dataclass
class RecordedNote:
    start_sec: float
    end_sec: float
    midi: int
    velocity: int
    patch: int | str


class RealtimeSynth:
    """Thread-safe real-time polyphonic YM2612 / YM2608 synthesizer and VGM player."""

    def __init__(
        self,
        chip: ChipType = ChipType.YM2612,
        sample_rate: int = 44100,
        blocksize: int = 512,
        a4_hz: float = 440.0,
        patch: int | str = 0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.blocksize = int(blocksize)
        self.chip_type = chip
        self.a4_hz = float(a4_hz)
        self.current_patch_ref: int | str = patch
        self.current_patch: FMPatch = get_patch(patch)

        self._chip: YM2612 | YM2608 = self._make_chip(chip)
        self._voices: list[_VoiceSlot] = [_VoiceSlot(channel=i) for i in range(6)]
        self._voice_seq = 0
        self._cmd_queue: queue.SimpleQueue[tuple[str, tuple[Any, ...]]] = queue.SimpleQueue()
        self._stream: Any = None
        self._running = False

        # Background VGM song playback state (owned exclusively by audio thread)
        self._play_vgm: VGMFile | None = None
        self._play_chip_2612: YM2612 | None = None
        self._play_chip_2608: YM2608 | None = None
        self._play_cmd_idx: int = 0
        self._play_wait_rem: float = 0.0
        self._play_pcm_pos: int = 0
        self._play_elapsed_samples: int = 0
        self._play_loop: bool = False
        self._is_playing_song: bool = False

        # Live keyboard note recording
        self._recording: bool = False
        self._rec_start_time: float = 0.0
        self._rec_open: dict[int, tuple[float, int, int | str]] = {}
        self.recorded_notes: list[RecordedNote] = []

        # Initialize all 6 live FM channels with the selected patch
        for ch in range(6):
            self._chip.load_patch(ch, self.current_patch)

    def _make_chip(self, chip_type: ChipType) -> YM2612 | YM2608:
        if chip_type == ChipType.YM2608:
            c = YM2608(clock=YM2608_CLOCK, sample_rate=self.sample_rate, sch_enabled_default=True)
            c.write_register(0, 0x29, 0x80)
            c.write_register(0, 0x11, 0x3F)
            for i in range(6):
                c.write_register(0, 0x18 + i, 0xDF)
            return c
        return YM2612(clock=YM2612_CLOCK_NTSC, sample_rate=self.sample_rate, dac_9bit=True)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_playing_song(self) -> bool:
        return self._is_playing_song

    @property
    def playback_seconds(self) -> float:
        return self._play_elapsed_samples / float(self.sample_rate)

    def start(self) -> bool:
        """Open and start the low-latency sounddevice stereo float32 stream.

        Returns False gracefully if sounddevice/PortAudio is unavailable.
        """
        if self._running:
            return True
        try:
            import sounddevice as sd
        except ImportError:
            return False

        def callback(outdata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
            outdata[:] = self.render_block(frames)

        try:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                blocksize=self.blocksize,
                channels=2,
                dtype="float32",
                latency="low",
                callback=callback,
            )
            self._stream.start()
            self._running = True
            return True
        except Exception:
            self._stream = None
            self._running = False
            return False

    def stop(self) -> None:
        """Stop and close the audio stream cleanly."""
        self.stop_song()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._running = False

    def __enter__(self) -> RealtimeSynth:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()

    # ---- Thread-safe public controls ----

    def set_chip(self, chip: ChipType) -> None:
        self.chip_type = chip
        self._cmd_queue.put(("set_chip", (chip,)))

    def set_a4(self, a4_hz: float) -> None:
        if a4_hz <= 0:
            raise ValueError("A4 frequency must be positive")
        self.a4_hz = float(a4_hz)
        self._cmd_queue.put(("set_a4", (self.a4_hz,)))

    def set_patch(self, patch_ref: int | str | FMPatch) -> None:
        resolved = get_patch(patch_ref)
        self.current_patch_ref = patch_ref if not isinstance(patch_ref, FMPatch) else resolved.name
        self.current_patch = resolved
        self._cmd_queue.put(("set_patch", (resolved,)))

    def note_on(self, midi: int, velocity: int = 110) -> None:
        midi = max(0, min(127, int(midi)))
        velocity = max(1, min(127, int(velocity)))
        if self._recording and midi not in self._rec_open:
            self._rec_open[midi] = (time.monotonic() - self._rec_start_time, velocity, self.current_patch_ref)
        self._cmd_queue.put(("note_on", (midi, velocity)))

    def note_off(self, midi: int) -> None:
        midi = max(0, min(127, int(midi)))
        if self._recording and midi in self._rec_open:
            t0, vel, p_ref = self._rec_open.pop(midi)
            t1 = max(t0 + 0.03, time.monotonic() - self._rec_start_time)
            self.recorded_notes.append(RecordedNote(t0, t1, midi, vel, p_ref))
        self._cmd_queue.put(("note_off", (midi,)))

    def all_notes_off(self) -> None:
        if self._recording:
            now = time.monotonic() - self._rec_start_time
            for midi, (t0, vel, p_ref) in list(self._rec_open.items()):
                self.recorded_notes.append(RecordedNote(t0, max(t0 + 0.03, now), midi, vel, p_ref))
            self._rec_open.clear()
        self._cmd_queue.put(("all_notes_off", ()))

    def trigger_rhythm(self, instrument: int) -> None:
        """Trigger a YM2608 RSS drum hit (0..5 = BD, SD, TOP, HH, TOM, RIM)."""
        self._cmd_queue.put(("rhythm", (int(instrument) % 6,)))

    def play_song(self, song: Song, loop: bool = False) -> None:
        """Compile and stream a Song live through the audio engine."""
        vgm_data = export_vgm(song, compress=False)
        parsed = parse_vgm(vgm_data)
        self._cmd_queue.put(("play_vgm", (parsed, bool(loop))))

    def play_vgm(self, vgm: VGMFile | bytes, loop: bool = False) -> None:
        parsed = parse_vgm(vgm) if isinstance(vgm, (bytes, bytearray)) else vgm
        self._cmd_queue.put(("play_vgm", (parsed, bool(loop))))

    def stop_song(self) -> None:
        self._cmd_queue.put(("stop_vgm", ()))

    # ---- Recording helpers ----

    def start_recording(self) -> None:
        self.recorded_notes.clear()
        self._rec_open.clear()
        self._rec_start_time = time.monotonic()
        self._recording = True

    def stop_recording(self) -> list[RecordedNote]:
        if self._recording:
            now = time.monotonic() - self._rec_start_time
            for midi, (t0, vel, p_ref) in list(self._rec_open.items()):
                self.recorded_notes.append(RecordedNote(t0, max(t0 + 0.03, now), midi, vel, p_ref))
            self._rec_open.clear()
            self._recording = False
        return list(self.recorded_notes)

    def recorded_to_song(self, bpm: float = 120.0, title: str = "Live Recording") -> Song:
        """Convert recorded live keyboard notes into a polyphonic Song ready for WAV/VGM/MML/Staff."""
        notes = sorted(self.recorded_notes, key=lambda n: (n.start_sec, n.midi))
        beats_per_sec = bpm / 60.0
        # Allocate overlapping notes to separate FM channels (up to 6) cleanly
        channel_end: list[float] = [-1.0] * 6
        tracks: list[Track] = [
            Track(name=f"FM{i + 1}", channel_kind=ChannelKind.FM, channel_index=i, patch=self.current_patch_ref)
            for i in range(6)
        ]
        t_offset = notes[0].start_sec if notes else 0.0
        for rn in notes:
            start_b = (rn.start_sec - t_offset) * beats_per_sec
            dur_b = max(0.0625, (rn.end_sec - rn.start_sec) * beats_per_sec)
            # Pick first free channel, or earliest-ending channel
            chosen = min(range(6), key=lambda idx: (channel_end[idx] > start_b, channel_end[idx]))
            channel_end[chosen] = start_b + dur_b
            tracks[chosen].events.append(
                NoteEvent(
                    start=start_b,
                    duration=dur_b,
                    pitch=rn.midi,
                    velocity=rn.velocity,
                    gate=0.95,
                    patch=rn.patch,
                )
            )
        active_tracks = [t for t in tracks if t.events]
        if not active_tracks:
            active_tracks = [tracks[0]]
        return Song(
            title=title,
            chip=self.chip_type,
            a4_hz=self.a4_hz,
            tracks=active_tracks,
        )

    # ---- Audio-thread command processing & block rendering ----

    def _allocate_voice(self, midi: int) -> _VoiceSlot:
        # 1. Reuse slot already playing the same MIDI pitch
        for v in self._voices:
            if v.midi == midi:
                return v
        # 2. Pick completely silent slot
        for v in self._voices:
            if not v.active and not self._chip.fm.channels[v.channel].is_active:
                return v
        # 3. Pick oldest released slot
        released = [v for v in self._voices if not v.active]
        if released:
            return min(released, key=lambda v: v.released_seq)
        # 4. Steal oldest held voice
        return min(self._voices, key=lambda v: v.started_seq)

    def _drain_commands(self) -> None:
        while True:
            try:
                cmd, args = self._cmd_queue.get_nowait()
            except queue.Empty:
                break

            if cmd == "set_chip":
                self._chip = self._make_chip(args[0])
                for v in self._voices:
                    v.midi = None
                    v.active = False
                    self._chip.load_patch(v.channel, self.current_patch)
            elif cmd == "set_a4":
                self.a4_hz = args[0]
            elif cmd == "set_patch":
                patch = args[0]
                for ch in range(6):
                    self._chip.load_patch(ch, patch)
            elif cmd == "note_on":
                midi, velocity = args
                slot = self._allocate_voice(midi)
                self._voice_seq += 1
                slot.midi = midi
                slot.active = True
                slot.started_seq = self._voice_seq
                self._chip.key_off(slot.channel)
                self._chip.load_patch(slot.channel, self.current_patch, velocity=velocity)
                self._chip.set_frequency(slot.channel, midi_to_freq(midi, a4=self.a4_hz))
                self._chip.key_on(slot.channel)
            elif cmd == "note_off":
                (midi,) = args
                for slot in self._voices:
                    if slot.active and slot.midi == midi:
                        slot.active = False
                        self._voice_seq += 1
                        slot.released_seq = self._voice_seq
                        self._chip.key_off(slot.channel)
            elif cmd == "all_notes_off":
                for slot in self._voices:
                    slot.active = False
                    self._chip.key_off(slot.channel)
            elif cmd == "rhythm":
                (inst,) = args
                if isinstance(self._chip, YM2608):
                    self._chip.write_register(0, 0x10, 1 << inst)
            elif cmd == "play_vgm":
                parsed, loop = args
                self._play_vgm = parsed
                self._play_loop = loop
                self._play_cmd_idx = 0
                self._play_wait_rem = 0.0
                self._play_pcm_pos = 0
                self._play_elapsed_samples = 0
                self._play_chip_2612 = (
                    YM2612(clock=parsed.ym2612_clock, sample_rate=self.sample_rate, dac_9bit=True)
                    if parsed.ym2612_clock > 0
                    else None
                )
                self._play_chip_2608 = (
                    YM2608(clock=parsed.ym2608_clock, sample_rate=self.sample_rate, sch_enabled_default=False)
                    if parsed.ym2608_clock > 0
                    else None
                )
                self._is_playing_song = True
            elif cmd == "stop_vgm":
                self._is_playing_song = False
                self._play_vgm = None
                self._play_chip_2612 = None
                self._play_chip_2608 = None

    def _render_song_block(self, frames: int) -> np.ndarray:
        out = np.zeros((frames, 2), dtype=np.float32)
        vgm = self._play_vgm
        if not self._is_playing_song or vgm is None:
            return out

        rate_scale = self.sample_rate / float(VGM_SAMPLE_RATE)
        pos = 0
        cmds = vgm.commands
        n_cmds = len(cmds)
        ym2612 = self._play_chip_2612
        ym2608 = self._play_chip_2608
        pcm_bank = vgm.pcm_bank

        def is_dac_or_wait(idx: int) -> bool:
            c = cmds[idx]
            return c.kind in ("wait", "dac_seek", "dac_write") or (
                c.kind == "ym2612" and c.port == 0 and c.reg == 0x2A
            )

        while pos < frames and self._is_playing_song:
            # Coalesce pending wait + contiguous DAC/wait commands up to remaining frames
            if self._play_wait_rem >= 1.0 or (self._play_cmd_idx < n_cmds and is_dac_or_wait(self._play_cmd_idx)):
                span_start = pos
                dac_segments: list[tuple[int, int, int]] = []
                cur_dac = ym2612.dac_sample if ym2612 is not None else 0x80

                while pos < frames:
                    if self._play_wait_rem >= 1.0:
                        n = min(frames - pos, int(self._play_wait_rem))
                        if ym2612 is not None and ym2612.dac_enabled:
                            dac_segments.append((pos - span_start, pos - span_start + n, cur_dac))
                        self._play_wait_rem -= n
                        self._play_elapsed_samples += n
                        pos += n
                        if pos >= frames:
                            break
                        continue

                    if self._play_cmd_idx >= n_cmds or not is_dac_or_wait(self._play_cmd_idx):
                        break

                    c = cmds[self._play_cmd_idx]
                    self._play_cmd_idx += 1
                    if c.kind == "wait":
                        self._play_wait_rem += c.samples * rate_scale
                    elif c.kind == "dac_seek":
                        self._play_pcm_pos = c.offset
                    elif c.kind == "dac_write":
                        if self._play_pcm_pos < len(pcm_bank):
                            cur_dac = pcm_bank[self._play_pcm_pos]
                            self._play_pcm_pos += 1
                        self._play_wait_rem += c.samples * rate_scale
                    elif c.kind == "ym2612" and c.port == 0 and c.reg == 0x2A:
                        cur_dac = c.val

                if ym2612 is not None:
                    ym2612.dac_sample = cur_dac

                span_len = pos - span_start
                if span_len > 0:
                    if ym2612 is not None:
                        out[span_start:pos] += ym2612.fm.render_stereo(
                            span_len, skip_ch6=ym2612.dac_enabled, channel_gain=0.22
                        )
                        if ym2612.dac_enabled and dac_segments:
                            ch6 = ym2612.fm.channels[5]
                            if ch6.pan_left or ch6.pan_right:
                                dac_wave = np.empty(span_len, dtype=np.float32)
                                for s0, s1, bval in dac_segments:
                                    dac_wave[s0:s1] = ((bval - 128) / 128.0) * 0.28
                                if ch6.pan_left:
                                    out[span_start:pos, 0] += dac_wave
                                if ch6.pan_right:
                                    out[span_start:pos, 1] += dac_wave
                    if ym2608 is not None:
                        out[span_start:pos] += ym2608.render_stereo(span_len)
                continue

            if self._play_cmd_idx >= n_cmds:
                self._is_playing_song = False
                break

            c = cmds[self._play_cmd_idx]
            self._play_cmd_idx += 1
            if c.kind == "ym2612" and ym2612 is not None:
                ym2612.write_register(c.port, c.reg, c.val)
            elif c.kind == "ym2608" and ym2608 is not None:
                ym2608.write_register(c.port, c.reg, c.val)
            elif c.kind == "end":
                if self._play_loop and vgm.loop_command_index is not None:
                    self._play_cmd_idx = vgm.loop_command_index
                else:
                    self._is_playing_song = False
                    break

        return out

    def render_block(self, frames: int) -> np.ndarray:
        """Render the next `frames` stereo float32 samples (called by audio stream or tests)."""
        self._drain_commands()
        live = self._chip.render_stereo(frames)
        if self._is_playing_song:
            song_buf = self._render_song_block(frames)
            return np.clip(live + song_buf, -1.0, 1.0).astype(np.float32)
        return live
