"""Tests for MML parsing, custom FM patches, loops, chords, and MML round-trip export."""

from ym_music.mml import parse_mml, song_to_mml
from ym_music.renderer import render_song
from ym_music.song import ChannelKind, ChipType
from ym_music.theory import parse_note_name


def test_parse_mml_multi_track_and_custom_patch() -> None:
    src = """
    ; Comment line
    #title Space Harrier Sketch
    #author TestComposer
    #chip ym2608
    #a4 444
    #tempo 140
    #key Dm

    @20 = { alg=4 fb=5 name="custom_synth" | mul=1 dt=0 tl=20 ar=31 d1r=8 d2r=1 sl=2 rr=7 | mul=1 dt=0 tl=8 ar=31 d1r=5 d2r=0 sl=1 rr=8 | mul=2 dt=5 tl=26 ar=31 d1r=10 d2r=1 sl=3 rr=7 | mul=1 dt=1 tl=10 ar=31 d1r=5 d2r=0 sl=1 rr=8 }

    A @20 pL o4 l8 L [ d f a : > c ]2
    B @2 pR o2 l4 d a
    G o5 l8 d f a > d
    R l8 {bh} s h c
    """
    song = parse_mml(src)
    assert song.title == "Space Harrier Sketch"
    assert song.author == "TestComposer"
    assert song.chip == ChipType.YM2608
    assert song.a4_hz == 444.0
    assert song.bpm_at(0.0) == 140.0
    assert song.key_signature == "Dm"
    assert 20 in song.custom_patches
    assert song.custom_patches[20].name == "custom_synth"
    assert song.loop_beat == 0.0

    # Track A loop [ d f a : > c ]2 -> d4 f4 a4 c5 d5 f5 a5 (7 notes)
    trk_a = next(t for t in song.tracks if t.name == "FM1")
    assert trk_a.pan == 2  # Left
    assert len(trk_a.events) == 7
    assert trk_a.events[0].pitch == parse_note_name("D4")
    assert trk_a.events[3].pitch == parse_note_name("C5")

    # SSG & Rhythm tracks parsed cleanly
    assert any(t.channel_kind == ChannelKind.SSG for t in song.tracks)
    trk_r = next(t for t in song.tracks if t.channel_kind == ChannelKind.RHYTHM)
    assert len(trk_r.events) == 5  # {bh} = 2 simultaneous events + s + h + c


def test_mml_positional_patch_and_chords_and_ties() -> None:
    src = """
    #chip ym2612
    @21 = {
      4, 5,
      31, 10, 1, 7, 2, 22, 1, 1, 0,
      31,  6, 1, 8, 1, 10, 0, 1, 0,
      31, 12, 2, 7, 3, 26, 1, 2, 6,
      31,  6, 1, 8, 1, 12, 0, 1, 5
    }
    A @21 o4 l4 {c e g}2 c4&c4
    """
    song = parse_mml(src)
    assert 21 in song.custom_patches
    assert song.custom_patches[21].algorithm == 4
    assert song.custom_patches[21].feedback == 5
    evs = song.tracks[0].events
    # Chord has 3 notes at beat 0.0, tied c4&c4 merges into single 2-beat note at beat 2.0
    chord_evs = [e for e in evs if e.start == 0.0]
    assert {e.pitch for e in chord_evs} == {60, 64, 67}
    tied_ev = [e for e in evs if e.start == 2.0][0]
    assert tied_ev.pitch == 60
    assert abs(tied_ev.duration - 2.0) < 1e-6

    # Polyphonic MML chord renders cleanly without throwing
    audio = render_song(song, sample_rate=22050)
    assert audio.shape[0] > 10000


def test_song_to_mml_roundtrip() -> None:
    src = """
    #title Roundtrip
    #chip ym2612
    #a4 440
    #tempo 120
    A @0 o4 l4 c d e f g2
    """
    s1 = parse_mml(src)
    mml_out = song_to_mml(s1)
    s2 = parse_mml(mml_out)
    assert [e.pitch for e in s2.tracks[0].events] == [60, 62, 64, 65, 67]
    assert abs(s2.tracks[0].events[-1].duration - 2.0) < 0.05
