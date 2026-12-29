"""Tests for MusicXML (.musicxml/.mxl), ABC notation, ASCII staff/tab, and score processor."""

import zipfile
from pathlib import Path

from ym_music.song import ChannelKind, ChipType
from ym_music.staff import (
    clamp_to_chip_range,
    export_abc,
    export_musicxml,
    load_musicxml,
    load_score,
    parse_abc,
    parse_ascii_staff,
    parse_musicxml,
    quantize_song,
    render_ascii_staff,
    split_polyphony_to_channels,
    summarize_song,
    transpose_song,
)
from ym_music.theory import parse_note_name

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_musicxml_and_compressed_mxl_roundtrip(tmp_path: Path) -> None:
    song = load_musicxml(EXAMPLES / "prelude.musicxml")
    assert song.title == "Mini FM Prelude"
    assert song.bpm_at(0.0) == 116.0
    assert len(song.tracks) == 2  # Grand staff: treble + bass
    assert song.tracks[0].clef == "treble"
    assert song.tracks[1].clef == "bass"
    # Treble beat 0 has C5 + E5 chord
    treble_b0 = {e.pitch for e in song.tracks[0].events if e.start == 0.0}
    assert treble_b0 == {parse_note_name("C5"), parse_note_name("E5")}

    # Export to MusicXML and package as compressed .mxl archive
    xml_text = export_musicxml(song)
    mxl_path = tmp_path / "score.mxl"
    with zipfile.ZipFile(mxl_path, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container><rootfiles><rootfile full-path="score.xml"/></rootfiles></container>',
        )
        zf.writestr("score.xml", xml_text)

    reloaded = load_score(mxl_path)
    assert reloaded.title == "Mini FM Prelude"
    assert len(reloaded.tracks) == 2
    assert len(reloaded.tracks[0].events) == len(song.tracks[0].events)

    # Also test split_polyphony_to_channels separates the C5+E5 chord across distinct FM channels
    split = split_polyphony_to_channels(song)
    assert len(split.tracks) >= 3
    ch_ids = {(t.channel_kind, t.channel_index) for t in split.tracks}
    assert len(ch_ids) == len(split.tracks)


def test_abc_notation_parsing_and_export() -> None:
    song = load_score(EXAMPLES / "harbor_breeze.abc")
    assert song.title == "Harbor Breeze"
    assert song.key_signature == "G"
    assert song.bpm_at(0.0) == 124.0
    assert len(song.tracks) == 2
    # In K:G, 'f' (F5) must automatically be sharpened to F#5 (MIDI 78)!
    melody_pitches = [e.pitch for e in song.tracks[0].events]
    assert parse_note_name("F#5") in melody_pitches
    assert parse_note_name("F5") not in melody_pitches
    # Repeat |: ... :| doubles the bar sequence
    assert len(song.tracks[0].events) >= 24

    # Export ABC and re-parse cleanly
    abc_out = export_abc(song)
    reparsed = parse_abc(abc_out)
    assert reparsed.title == "Harbor Breeze"
    assert len(reparsed.tracks) == 2


def test_ascii_music_staff_and_tablature() -> None:
    staff_song = load_score(EXAMPLES / "melody.staff")
    assert staff_song.title == "Treble Staff Sketch"
    pitches = [e.pitch for e in staff_song.tracks[0].events]
    assert pitches[:5] == [
        parse_note_name("E4"),
        parse_note_name("G4"),
        parse_note_name("A4"),
        parse_note_name("C5"),
        parse_note_name("D5"),
    ]

    # Render back to ASCII staff text
    ascii_out = render_ascii_staff(staff_song)
    assert "F5|" in ascii_out and "E4|" in ascii_out

    # Parse 4-string bass tablature + verify double-digit frets!
    tab_song = load_score(EXAMPLES / "bassline.tab")
    assert tab_song.tracks[0].clef == "bass"
    tab_pitches = [e.pitch for e in tab_song.tracks[0].events]
    assert tab_pitches[0] == parse_note_name("E1")  # Open E string on bass
    assert tab_pitches[1] == parse_note_name("B1")  # Fret 2 on A1 string

    # Double-digit fret check (fret 12 on E4 guitar string = E5)
    g_tab = parse_ascii_staff("e|--0--12--|\nB|---------|\nG|---------|\nD|---------|\nA|---------|\nE|---------|")
    assert [e.pitch for e in g_tab.tracks[0].events] == [parse_note_name("E4"), parse_note_name("E5")]


def test_score_processing_utilities() -> None:
    song = parse_abc("X:1\nT:Proc\nM:4/4\nL:1/4\nK:C\nC E G c\n")
    up = transpose_song(song, 5)
    assert [e.pitch for e in up.tracks[0].events] == [65, 69, 72, 77]

    # Perturb timing and quantize back
    song.tracks[0].events[1].start = 1.07
    q = quantize_song(song, grid_beats=0.25)
    assert q.tracks[0].events[1].start == 1.0

    # Clamp extreme pitches cleanly into chip range
    song.tracks[0].events[0].pitch = 10
    song.tracks[0].events[1].pitch = 122
    clamped = clamp_to_chip_range(song)
    assert all(24 <= e.pitch <= 108 for e in clamped.tracks[0].events)

    summary = summarize_song(song)
    assert summary["title"] == "Proc"
    assert summary["note_count"] == 4
