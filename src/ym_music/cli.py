"""Unified command-line interface for the YM2612 / YM2608 Music Maker."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ym_music.audio import RealtimeSynth
from ym_music.mml import song_to_mml
from ym_music.patches import PRESET_PATCHES
from ym_music.renderer import render_song, render_vgm, write_wav
from ym_music.song import ChannelKind, ChipType, NoteEvent, Song, TempoChange, Track
from ym_music.staff.abc import export_abc
from ym_music.staff.ascii_staff import render_ascii_staff
from ym_music.staff.musicxml import export_musicxml
from ym_music.staff.processor import (
    clamp_to_chip_range,
    load_score,
    quantize_song,
    split_polyphony_to_channels,
    summarize_song,
    transpose_song,
)
from ym_music.theory import parse_note_name
from ym_music.vgm import export_vgm, load_vgm


def _parse_chip(val: str | None) -> ChipType | None:
    if val is None:
        return None
    low = val.strip().lower()
    if low in ("ym2612", "2612", "opn2"):
        return ChipType.YM2612
    if low in ("ym2608", "2608", "opna"):
        return ChipType.YM2608
    raise argparse.ArgumentTypeError(f"Unknown chip {val!r} (expected 'ym2612' or 'ym2608')")


def _apply_processing(song: Song, args: argparse.Namespace) -> Song:
    if getattr(args, "transpose", 0):
        song = transpose_song(song, args.transpose)
    if getattr(args, "quantize", 0.0) and args.quantize > 0:
        song = quantize_song(song, args.quantize)
    if getattr(args, "split_polyphony", False):
        song = split_polyphony_to_channels(song)
    if getattr(args, "clamp_range", False):
        song = clamp_to_chip_range(song)
    return song


def _cmd_render(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    ext = in_path.suffix.lower()

    if ext in (".vgm", ".vgz"):
        vgm = load_vgm(in_path)
        audio = render_vgm(
            vgm,
            sample_rate=args.rate,
            loops=args.loops,
            dac_9bit=not args.clean_dac,
            ladder_effect=args.ladder,
        )
    else:
        song = load_score(in_path, chip=_parse_chip(args.chip), a4_hz=args.a4)
        song = _apply_processing(song, args)
        audio = render_song(
            song,
            sample_rate=args.rate,
            loops=args.loops,
            dac_9bit=not args.clean_dac,
            ladder_effect=args.ladder,
        )

    write_wav(out_path, audio, sample_rate=args.rate, normalize=not args.no_normalize)
    dur = len(audio) / float(args.rate)
    print(f"Rendered {in_path.name} -> {out_path} ({dur:.2f}s stereo @ {args.rate} Hz)")
    return 0


def _cmd_vgm(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    song = load_score(in_path, chip=_parse_chip(args.chip), a4_hz=args.a4)
    song = _apply_processing(song, args)
    data = export_vgm(song, path=out_path)
    print(f"Exported {song.chip.value.upper()} VGM -> {out_path} ({len(data)} bytes, A4={song.a4_hz:g} Hz)")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    song = load_score(in_path, chip=_parse_chip(args.chip), a4_hz=args.a4)
    song = _apply_processing(song, args)

    ext = out_path.suffix.lower()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if ext == ".mml":
        out_path.write_text(song_to_mml(song), encoding="utf-8")
    elif ext in (".musicxml", ".xml"):
        export_musicxml(song, path=out_path)
    elif ext == ".abc":
        out_path.write_text(export_abc(song), encoding="utf-8")
    elif ext in (".staff", ".txt"):
        out_path.write_text(render_ascii_staff(song), encoding="utf-8")
    elif ext in (".vgm", ".vgz"):
        export_vgm(song, path=out_path)
    else:
        raise ValueError(f"Unsupported conversion target extension: {ext!r}")
    print(f"Converted {in_path.name} -> {out_path}")
    return 0


def _cmd_note(args: argparse.Namespace) -> int:
    """Synthesize a sequence of note names (e.g. C4 E4 G4 C5) at arbitrary A4 tuning."""
    chip = _parse_chip(args.chip) or ChipType.YM2612
    patch_ref: int | str = int(args.patch) if args.patch.isdigit() else args.patch
    bpm = 120.0
    beat_dur = args.duration * (bpm / 60.0)
    events: list[NoteEvent] = []
    cur = 0.0
    for token in args.notes:
        midi = parse_note_name(token)
        events.append(NoteEvent(start=cur, duration=beat_dur, pitch=midi, velocity=110, gate=0.9))
        cur += beat_dur

    song = Song(
        title="Note Sequence",
        chip=chip,
        a4_hz=args.a4,
        tempo_changes=[TempoChange(0.0, bpm)],
        tracks=[Track(name="FM1", channel_kind=ChannelKind.FM, channel_index=0, patch=patch_ref, events=events)],
    )
    if args.vgm:
        export_vgm(song, path=args.vgm)
        print(f"Exported VGM: {args.vgm}")
    if args.output:
        audio = render_song(song, sample_rate=args.rate)
        write_wav(args.output, audio, sample_rate=args.rate)
        print(f"Rendered WAV: {args.output} ({len(audio) / args.rate:.2f}s, A4={args.a4:g} Hz)")
    if args.play or (not args.output and not args.vgm):
        with RealtimeSynth(chip=chip, a4_hz=args.a4, patch=patch_ref) as synth:
            if not synth.is_running:
                print("Audio output unavailable; specify -o out.wav or --vgm out.vgm", file=sys.stderr)
                return 1
            synth.play_song(song)
            while synth.is_playing_song:
                time.sleep(0.05)
    return 0


def _cmd_play(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    ext = in_path.suffix.lower()
    with RealtimeSynth() as synth:
        if not synth.is_running:
            print("Failed to open sounddevice audio output.", file=sys.stderr)
            return 1
        if ext in (".vgm", ".vgz"):
            vgm = load_vgm(in_path)
            print(f"Playing VGM: {in_path.name} (Ctrl+C to stop)")
            synth.play_vgm(vgm, loop=args.loop)
        else:
            song = load_score(in_path, chip=_parse_chip(args.chip), a4_hz=args.a4)
            print(f"Playing '{song.title}' on {song.chip.value.upper()} (A4={song.a4_hz:g} Hz) — Ctrl+C to stop")
            synth.play_song(song, loop=args.loop)
        try:
            while synth.is_playing_song:
                time.sleep(0.05)
        except KeyboardInterrupt:
            synth.stop_song()
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if in_path.suffix.lower() in (".vgm", ".vgz"):
        vgm = load_vgm(in_path)
        print(f"File:          {in_path.name}")
        print(f"VGM Version:   {vgm.version >> 8}.{(vgm.version & 0xFF):02x}")
        print(f"YM2612 Clock:  {vgm.ym2612_clock} Hz")
        print(f"YM2608 Clock:  {vgm.ym2608_clock} Hz")
        print(f"Duration:      {vgm.total_samples / 44100.0:.2f}s ({vgm.total_samples} samples)")
        print(f"Loop Samples:  {vgm.loop_samples}")
        print(f"PCM Bank:      {len(vgm.pcm_bank)} bytes")
        print(f"Commands:      {len(vgm.commands)}")
        if vgm.gd3:
            print(f"Title:         {vgm.gd3.track_name_en}")
            print(f"Author:        {vgm.gd3.author_en}")
            print(f"System:        {vgm.gd3.system_name_en}")
            print(f"Notes:         {vgm.gd3.notes}")
        return 0

    song = load_score(in_path, chip=_parse_chip(args.chip), a4_hz=args.a4)
    summary = summarize_song(song)
    print(f"Title:         {summary['title']}")
    if summary["author"]:
        print(f"Author:        {summary['author']}")
    print(f"Chip:          {summary['chip'].upper()} ({summary['clock_hz']} Hz)")
    print(f"Tuning:        A4 = {summary['a4_hz']:g} Hz")
    print(f"Tempo / Key:   {summary['bpm']:g} BPM | Key {summary['key']}")
    print(f"Length:        {summary['total_beats']} beats ({summary['total_seconds']}s)")
    print(f"Notes / Range: {summary['note_count']} events ({summary['pitch_min']} .. {summary['pitch_max']})")
    for t in summary["tracks"]:
        print(f"  - {t['name']:<16} {t['kind'].upper()}[{t['channel']}] patch={t['patch']} clef={t['clef']} ({t['events']} events)")
    if args.staff:
        print("\n" + render_ascii_staff(song))
    return 0


def _cmd_presets(_args: argparse.Namespace) -> int:
    print(f"{'ID':>2}  {'Name':<14}  {'Alg':>3}  {'FB':>2}  Operators (MUL/TL/AR/D1R/SL/RR)")
    print("-" * 76)
    for idx, p in enumerate(PRESET_PATCHES):
        ops_str = "  ".join(f"{o.mul}/{o.tl}/{o.ar}/{o.d1r}/{o.sl}/{o.rr}" for o in p.operators)
        print(f"{idx:>2}  {p.name:<14}  {p.algorithm:>3}  {p.feedback:>2}  {ops_str}")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from ym_music.gui import launch_gui

    chip = _parse_chip(args.chip) or ChipType.YM2612
    patch_ref: int | str = int(args.patch) if args.patch.isdigit() else args.patch
    initial = load_score(args.file, chip=_parse_chip(args.chip), a4_hz=args.a4) if args.file else None
    launch_gui(initial_song=initial, chip=chip, a4_hz=args.a4 or 440.0, patch=patch_ref)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ym-music",
        description="YM2612 (OPN2) & YM2608 (OPNA) FM/SSG/Rhythm Music Maker",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # render
    p_ren = sub.add_parser("render", help="Render MML / MusicXML / ABC / ASCII Staff / VGM to WAV")
    p_ren.add_argument("input", help="Input score or .vgm/.vgz file")
    p_ren.add_argument("-o", "--output", required=True, help="Output .wav path")
    p_ren.add_argument("--chip", choices=["ym2612", "ym2608"], default=None)
    p_ren.add_argument("--a4", type=float, default=None, help="A4 tuning frequency in Hz (e.g. 440, 444, 639)")
    p_ren.add_argument("--rate", type=int, default=44100, help="Output sample rate in Hz")
    p_ren.add_argument("--loops", type=int, default=1, help="Number of loop passes to render")
    p_ren.add_argument("--transpose", type=int, default=0, help="Transpose semitones")
    p_ren.add_argument("--quantize", type=float, default=0.0, help="Quantize grid in beats (e.g. 0.25)")
    p_ren.add_argument("--clean-dac", action="store_true", help="Disable YM2612 9-bit DAC quantization")
    p_ren.add_argument("--ladder", action="store_true", help="Enable YM2612 discrete DAC crossover ladder effect")
    p_ren.add_argument("--no-normalize", action="store_true", help="Write raw chip mix level without peak normalization")
    p_ren.set_defaults(func=_cmd_render)

    # vgm
    p_vgm = sub.add_parser("vgm", help="Export MML / MusicXML / ABC / ASCII Staff to .vgm or .vgz")
    p_vgm.add_argument("input", help="Input score file")
    p_vgm.add_argument("-o", "--output", required=True, help="Output .vgm or .vgz path")
    p_vgm.add_argument("--chip", choices=["ym2612", "ym2608"], default=None)
    p_vgm.add_argument("--a4", type=float, default=None, help="A4 tuning frequency in Hz")
    p_vgm.add_argument("--transpose", type=int, default=0)
    p_vgm.add_argument("--quantize", type=float, default=0.0)
    p_vgm.add_argument("--split-polyphony", action="store_true")
    p_vgm.add_argument("--clamp-range", action="store_true")
    p_vgm.set_defaults(func=_cmd_vgm)

    # convert
    p_conv = sub.add_parser("convert", help="Convert between MML, MusicXML, ABC, ASCII staff, and VGM")
    p_conv.add_argument("input")
    p_conv.add_argument("-o", "--output", required=True)
    p_conv.add_argument("--chip", choices=["ym2612", "ym2608"], default=None)
    p_conv.add_argument("--a4", type=float, default=None)
    p_conv.add_argument("--transpose", type=int, default=0)
    p_conv.add_argument("--quantize", type=float, default=0.0)
    p_conv.add_argument("--split-polyphony", action="store_true")
    p_conv.add_argument("--clamp-range", action="store_true")
    p_conv.set_defaults(func=_cmd_convert)

    # note
    p_note = sub.add_parser("note", help="Synthesize explicit notes (e.g. C4 E4 G4 C5) with custom --a4 tuning")
    p_note.add_argument("notes", nargs="+", help="Scientific pitch names (e.g. C4 E4 G4 C5)")
    p_note.add_argument("-o", "--output", default=None, help="Optional WAV output file")
    p_note.add_argument("--vgm", default=None, help="Optional VGM/VGZ output file")
    p_note.add_argument("--chip", choices=["ym2612", "ym2608"], default="ym2612")
    p_note.add_argument("--patch", default="0", help="Preset index (0..15) or name (e.g. brass, slap_bass)")
    p_note.add_argument("--a4", type=float, default=440.0, help="A4 reference frequency (440, 444, 639, ...)")
    p_note.add_argument("--duration", type=float, default=0.5, help="Duration per note in seconds")
    p_note.add_argument("--rate", type=int, default=44100)
    p_note.add_argument("--play", action="store_true", help="Also play through live speakers")
    p_note.set_defaults(func=_cmd_note)

    # play
    p_play = sub.add_parser("play", help="Play a score or VGM file live through speakers")
    p_play.add_argument("input")
    p_play.add_argument("--chip", choices=["ym2612", "ym2608"], default=None)
    p_play.add_argument("--a4", type=float, default=None)
    p_play.add_argument("--loop", action="store_true")
    p_play.set_defaults(func=_cmd_play)

    # info
    p_info = sub.add_parser("info", help="Inspect a score or VGM/VGZ file")
    p_info.add_argument("input")
    p_info.add_argument("--chip", choices=["ym2612", "ym2608"], default=None)
    p_info.add_argument("--a4", type=float, default=None)
    p_info.add_argument("--staff", action="store_true", help="Also render an ASCII music staff preview")
    p_info.set_defaults(func=_cmd_info)

    # presets
    p_pre = sub.add_parser("presets", help="List built-in 4-operator FM preset patches")
    p_pre.set_defaults(func=_cmd_presets)

    # gui
    p_gui = sub.add_parser("gui", help="Launch the interactive Grand Staff + Piano Roll YM synth GUI")
    p_gui.add_argument("file", nargs="?", default=None, help="Optional initial score file to open")
    p_gui.add_argument("--chip", choices=["ym2612", "ym2608"], default="ym2612")
    p_gui.add_argument("--a4", type=float, default=440.0)
    p_gui.add_argument("--patch", default="0")
    p_gui.set_defaults(func=_cmd_gui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
