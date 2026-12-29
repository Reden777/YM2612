"""Tests for the unified CLI commands and headless Grand Staff GUI geometry."""

from pathlib import Path

from ym_music.cli import main as cli_main
from ym_music.gui import (
    BASS_TOP_Y,
    STAFF_LINE_GAP,
    TREBLE_TOP_Y,
    ledger_line_ys,
    midi_for_staff_y,
    staff_y_for_midi,
)
from ym_music.vgm import load_vgm

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_cli_note_vgm_render_convert_info_presets(tmp_path: Path, capsys: object) -> None:
    # 1. `note` with custom --a4 444 & 639 (replaces 3fm.py & 4_639.py)
    wav444 = tmp_path / "n444.wav"
    vgm639 = tmp_path / "n639.vgm"
    assert cli_main(["note", "C4", "E4", "G4", "--a4", "444", "--patch", "brass", "-o", str(wav444)]) == 0
    assert wav444.exists() and wav444.stat().st_size > 1000

    assert cli_main(["note", "A4", "--a4", "639", "--chip", "ym2608", "--vgm", str(vgm639)]) == 0
    assert load_vgm(vgm639).ym2608_clock > 0

    # 2. `vgm` + `render` from MML, MusicXML, ABC, and ASCII tab
    out_vgz = tmp_path / "md.vgz"
    assert cli_main(["vgm", str(EXAMPLES / "megadrive_zone.mml"), "-o", str(out_vgz)]) == 0
    assert load_vgm(out_vgz).ym2612_clock > 0

    out_wav = tmp_path / "pc98.wav"
    assert cli_main(["render", str(EXAMPLES / "pc98_breeze.mml"), "--rate", "22050", "-o", str(out_wav)]) == 0
    assert out_wav.exists() and out_wav.stat().st_size > 4000

    # Render directly from generated .vgz
    out_vgz_wav = tmp_path / "from_vgz.wav"
    assert cli_main(["render", str(out_vgz), "--rate", "22050", "-o", str(out_vgz_wav)]) == 0
    assert out_vgz_wav.exists() and out_vgz_wav.stat().st_size > 4000

    # 3. `convert` MusicXML -> MML -> ABC -> ASCII staff
    mml_out = tmp_path / "prelude.mml"
    abc_out = tmp_path / "prelude.abc"
    staff_out = tmp_path / "prelude.staff"
    assert cli_main(["convert", str(EXAMPLES / "prelude.musicxml"), "--split-polyphony", "-o", str(mml_out)]) == 0
    assert cli_main(["convert", str(mml_out), "-o", str(abc_out)]) == 0
    assert cli_main(["convert", str(abc_out), "-o", str(staff_out)]) == 0
    assert mml_out.exists() and abc_out.exists() and staff_out.exists()

    # 4. `info` on score & VGM + `presets`
    assert cli_main(["info", str(EXAMPLES / "melody.staff"), "--staff"]) == 0
    assert cli_main(["info", str(out_vgz)]) == 0
    assert cli_main(["presets"]) == 0


def test_gui_grand_staff_geometry() -> None:
    """Verify Grand Staff note Y placement, click-to-MIDI mapping, and ledger lines."""
    # Treble top line F5 (MIDI 77) sits exactly at TREBLE_TOP_Y
    y_f5, clef_f5, acc_f5 = staff_y_for_midi(77)
    assert clef_f5 == "treble" and acc_f5 == 0 and y_f5 == TREBLE_TOP_Y
    assert ledger_line_ys(77, "treble") == []

    # Treble bottom line E4 (MIDI 64) sits 4 line-gaps below F5
    y_e4, clef_e4, _ = staff_y_for_midi(64)
    assert clef_e4 == "treble" and y_e4 == TREBLE_TOP_Y + 4 * STAFF_LINE_GAP
    assert midi_for_staff_y(y_e4) == 64

    # Middle C (C4 = MIDI 60) needs 1 ledger line below treble staff
    y_c4, clef_c4, _ = staff_y_for_midi(60)
    assert clef_c4 == "treble"
    assert ledger_line_ys(60, "treble") == [y_c4]
    assert midi_for_staff_y(y_c4) == 60

    # Bass top line A3 (MIDI 57) sits exactly at BASS_TOP_Y
    y_a3, clef_a3, _ = staff_y_for_midi(57)
    assert clef_a3 == "bass" and y_a3 == BASS_TOP_Y
    assert midi_for_staff_y(y_a3) == 57

    # Bass bottom line G2 (MIDI 43) sits 4 line-gaps below A3
    y_g2, clef_g2, _ = staff_y_for_midi(43)
    assert clef_g2 == "bass" and y_g2 == BASS_TOP_Y + 4 * STAFF_LINE_GAP
    assert midi_for_staff_y(y_g2) == 43
