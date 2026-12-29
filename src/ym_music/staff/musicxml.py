"""MusicXML (.musicxml / .xml / .mxl) reader and writer using Python stdlib XML + zipfile."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from ym_music.song import (
    ChannelKind,
    ChipType,
    NoteEvent,
    Song,
    TempoChange,
    TimeSignature,
    Track,
)
from ym_music.theory import (
    NATURAL_SEMITONES,
    NOTE_NAMES_SHARP,
    fifths_to_key_name,
    KEY_SIGNATURE_FIFTHS,
)

_DYNAMIC_TO_VEL: dict[str, int] = {
    "ppp": 24, "pp": 40, "p": 56, "mp": 72, "mf": 88, "f": 104, "ff": 118, "fff": 127,
}


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _find(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _strip_ns(child.tag) == name:
            return child
    return None


def _findall(elem: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in elem if _strip_ns(child.tag) == name]


def _text(elem: ET.Element | None, default: str = "") -> str:
    return elem.text.strip() if (elem is not None and elem.text) else default


def _extract_mxl_xml(path: Path) -> str:
    """Extract the root MusicXML document from a compressed .mxl ZIP archive."""
    with zipfile.ZipFile(path, "r") as zf:
        rootfile: str | None = None
        if "META-INF/container.xml" in zf.namelist():
            croot = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in croot.iter():
                if _strip_ns(elem.tag) == "rootfile" and elem.attrib.get("full-path"):
                    rootfile = elem.attrib["full-path"]
                    break
        if rootfile is None:
            xml_names = [n for n in zf.namelist() if n.lower().endswith((".xml", ".musicxml")) and not n.startswith("META-INF/")]
            if not xml_names:
                raise ValueError(f"No MusicXML file found inside {path}")
            rootfile = xml_names[0]
        return zf.read(rootfile).decode("utf-8", errors="replace")


def load_musicxml(
    path: str | Path,
    chip: ChipType = ChipType.YM2612,
    a4_hz: float = 440.0,
) -> Song:
    """Load a .musicxml, .xml, or compressed .mxl score file into a Song."""
    p = Path(path)
    if p.suffix.lower() == ".mxl" or zipfile.is_zipfile(p):
        xml_text = _extract_mxl_xml(p)
    else:
        xml_text = p.read_text(encoding="utf-8", errors="replace")
    return parse_musicxml(xml_text, chip=chip, a4_hz=a4_hz)


def parse_musicxml(
    xml_text: str,
    chip: ChipType = ChipType.YM2612,
    a4_hz: float = 440.0,
) -> Song:
    """Parse MusicXML (score-partwise) text into a multi-track Song."""
    root = ET.fromstring(xml_text)

    title = "Untitled Score"
    work = _find(root, "work")
    if work is not None:
        wt = _text(_find(work, "work-title"))
        if wt:
            title = wt
    mt = _text(_find(root, "movement-title"))
    if mt and title == "Untitled Score":
        title = mt

    author = ""
    ident = _find(root, "identification")
    if ident is not None:
        for creator in _findall(ident, "creator"):
            if creator.attrib.get("type", "").lower() in ("composer", ""):
                author = _text(creator)
                if author:
                    break

    part_names: dict[str, str] = {}
    plist = _find(root, "part-list")
    if plist is not None:
        for sp in _findall(plist, "score-part"):
            pid = sp.attrib.get("id", "")
            pname = _text(_find(sp, "part-name"), pid or "Part")
            part_names[pid] = pname

    tempo_changes: list[TempoChange] = []
    time_signatures: list[TimeSignature] = []
    key_signature = "C"
    tracks: list[Track] = []
    next_fm_ch = 0

    for p_idx, part in enumerate(_findall(root, "part")):
        pid = part.attrib.get("id", f"P{p_idx + 1}")
        pname = part_names.get(pid, pid)

        divisions = 1.0
        cur_beat = 0.0
        cur_vel = 96
        staff_events: dict[str, list[NoteEvent]] = {}
        staff_clefs: dict[str, str] = {}
        open_ties: dict[tuple[str, int], NoteEvent] = {}

        # Expand simple repeats (forward/backward barlines) at measure level
        raw_measures = _findall(part, "measure")
        measures: list[ET.Element] = []
        rep_start = 0
        for m_i, meas in enumerate(raw_measures):
            has_fwd = False
            has_bwd = False
            for bl in _findall(meas, "barline"):
                rep = _find(bl, "repeat")
                if rep is not None:
                    direction = rep.attrib.get("direction", "").lower()
                    if direction == "forward":
                        has_fwd = True
                    elif direction == "backward":
                        has_bwd = True
            if has_fwd:
                rep_start = len(measures)
            measures.append(meas)
            if has_bwd:
                measures.extend(measures[rep_start:])
                rep_start = len(measures)

        for meas in measures:
            measure_start_beat = cur_beat
            measure_max_beat = cur_beat
            prev_note_start = cur_beat

            for elem in meas:
                tag = _strip_ns(elem.tag)

                if tag == "attributes":
                    div_el = _find(elem, "divisions")
                    if div_el is not None and _text(div_el):
                        divisions = max(1.0, float(_text(div_el)))

                    key_el = _find(elem, "key")
                    if key_el is not None and p_idx == 0:
                        fifths_txt = _text(_find(key_el, "fifths"))
                        mode_txt = _text(_find(key_el, "mode"), "major")
                        if fifths_txt:
                            key_signature = fifths_to_key_name(int(fifths_txt), mode_txt)

                    time_el = _find(elem, "time")
                    if time_el is not None and p_idx == 0:
                        b_txt = _text(_find(time_el, "beats"))
                        bt_txt = _text(_find(time_el, "beat-type"))
                        if b_txt.isdigit() and bt_txt.isdigit():
                            time_signatures.append(
                                TimeSignature(measure_start_beat, int(b_txt), int(bt_txt))
                            )

                    for clef_el in _findall(elem, "clef"):
                        s_num = clef_el.attrib.get("number", "1")
                        sign = _text(_find(clef_el, "sign"), "G").upper()
                        staff_clefs[s_num] = "bass" if sign == "F" else ("percussion" if sign == "PERCUSSION" else "treble")

                elif tag == "direction":
                    # Check <sound tempo="..."/>
                    sound_el = _find(elem, "sound")
                    if sound_el is not None and "tempo" in sound_el.attrib:
                        bpm = float(sound_el.attrib["tempo"])
                        tempo_changes.append(TempoChange(cur_beat, bpm))
                    for dt in _findall(elem, "direction-type"):
                        metro = _find(dt, "metronome")
                        if metro is not None:
                            pm_txt = _text(_find(metro, "per-minute"))
                            if pm_txt:
                                try:
                                    tempo_changes.append(TempoChange(cur_beat, float(pm_txt)))
                                except ValueError:
                                    pass
                        dyn = _find(dt, "dynamics")
                        if dyn is not None:
                            for dchild in dyn:
                                dname = _strip_ns(dchild.tag).lower()
                                if dname in _DYNAMIC_TO_VEL:
                                    cur_vel = _DYNAMIC_TO_VEL[dname]

                elif tag == "sound":
                    if "tempo" in elem.attrib:
                        tempo_changes.append(TempoChange(cur_beat, float(elem.attrib["tempo"])))

                elif tag == "backup":
                    dur_txt = _text(_find(elem, "duration"), "0")
                    cur_beat = max(measure_start_beat, cur_beat - float(dur_txt) / divisions)

                elif tag == "forward":
                    dur_txt = _text(_find(elem, "duration"), "0")
                    cur_beat += float(dur_txt) / divisions
                    measure_max_beat = max(measure_max_beat, cur_beat)

                elif tag == "note":
                    if _find(elem, "grace") is not None:
                        continue
                    is_chord = _find(elem, "chord") is not None
                    dur_txt = _text(_find(elem, "duration"), "0")
                    dur_beats = max(0.0, float(dur_txt) / divisions)
                    note_start = prev_note_start if is_chord else cur_beat
                    staff_num = _text(_find(elem, "staff"), "1")

                    pitch_el = _find(elem, "pitch")
                    unpitched_el = _find(elem, "unpitched")

                    if pitch_el is not None:
                        step = _text(_find(pitch_el, "step"), "C").upper()
                        alter = int(round(float(_text(_find(pitch_el, "alter"), "0"))))
                        octave = int(_text(_find(pitch_el, "octave"), "4"))
                        midi = max(0, min(127, (octave + 1) * 12 + NATURAL_SEMITONES.get(step, 0) + alter))

                        tie_types = {t.attrib.get("type", "").lower() for t in _findall(elem, "tie")}
                        tie_key = (staff_num, midi)
                        if "stop" in tie_types and tie_key in open_ties:
                            open_ties[tie_key].duration += max(1e-4, dur_beats)
                            if "start" not in tie_types:
                                del open_ties[tie_key]
                        else:
                            ev = NoteEvent(
                                start=note_start,
                                duration=max(1e-4, dur_beats),
                                pitch=midi,
                                velocity=cur_vel,
                            )
                            staff_events.setdefault(staff_num, []).append(ev)
                            if "start" in tie_types:
                                open_ties[tie_key] = ev
                    elif unpitched_el is not None:
                        # Map percussion staff display-step loosely to YM drum indices
                        dstep = _text(_find(unpitched_el, "display-step"), "C").upper()
                        drum_map = {"F": 0, "C": 1, "G": 3, "A": 2, "E": 4, "D": 5}
                        ev = NoteEvent(
                            start=note_start,
                            duration=max(1e-4, dur_beats),
                            pitch=drum_map.get(dstep, 0),
                            velocity=cur_vel,
                        )
                        staff_events.setdefault(staff_num, []).append(ev)

                    if not is_chord:
                        prev_note_start = cur_beat
                        cur_beat += dur_beats
                        measure_max_beat = max(measure_max_beat, cur_beat)

            cur_beat = max(cur_beat, measure_max_beat)

        # Create one Track per staff inside this part
        for s_num in sorted(staff_events.keys()):
            clef = staff_clefs.get(s_num, "treble")
            evs = staff_events[s_num]
            if clef == "percussion":
                kind = ChannelKind.RHYTHM if chip == ChipType.YM2608 else ChannelKind.DAC
                ch_idx = 0
                patch = 0
            else:
                if next_fm_ch < 6:
                    kind = ChannelKind.FM
                    ch_idx = next_fm_ch
                    next_fm_ch += 1
                elif chip == ChipType.YM2608:
                    kind = ChannelKind.SSG
                    ch_idx = (next_fm_ch - 6) % 3
                    next_fm_ch += 1
                else:
                    kind = ChannelKind.FM
                    ch_idx = next_fm_ch % 6
                    next_fm_ch += 1
                patch = 2 if clef == "bass" else 0
            tlabel = pname if len(staff_events) == 1 else f"{pname} (Staff {s_num})"
            tracks.append(
                Track(
                    name=tlabel,
                    channel_kind=kind,
                    channel_index=ch_idx,
                    patch=patch,
                    clef=clef,
                    events=evs,
                )
            )

    if not tempo_changes:
        tempo_changes = [TempoChange(0.0, 120.0)]
    if not time_signatures:
        time_signatures = [TimeSignature(0.0, 4, 4)]

    song = Song(
        title=title,
        author=author,
        chip=chip,
        a4_hz=a4_hz,
        tempo_changes=tempo_changes,
        time_signatures=time_signatures,
        key_signature=key_signature,
        tracks=tracks,
    )
    song.sort_events()
    return song


def export_musicxml(song: Song, path: str | Path | None = None) -> str:
    """Export a Song to standard MusicXML 3.1 (score-partwise) XML."""
    divisions = 4  # 16th-note resolution per quarter note
    ts = song.time_signatures[0] if song.time_signatures else TimeSignature(0.0, 4, 4)
    beats_per_measure = ts.numerator * (4.0 / ts.denominator)
    fifths = KEY_SIGNATURE_FIFTHS.get(song.key_signature, 0)

    root = ET.Element("score-partwise", version="3.1")
    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = song.title
    ident = ET.SubElement(root, "identification")
    if song.author:
        creator = ET.SubElement(ident, "creator", type="composer")
        creator.text = song.author
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "ym-music 0.2.0"

    plist = ET.SubElement(root, "part-list")
    pitched_tracks = [t for t in song.tracks if t.channel_kind in (ChannelKind.FM, ChannelKind.SSG)]
    if not pitched_tracks:
        pitched_tracks = song.tracks or [Track(name="FM1")]

    for idx, trk in enumerate(pitched_tracks):
        sp = ET.SubElement(plist, "score-part", id=f"P{idx + 1}")
        ET.SubElement(sp, "part-name").text = trk.name

    total_measures = max(1, int((song.total_beats() + beats_per_measure - 1e-6) // beats_per_measure))

    for idx, trk in enumerate(pitched_tracks):
        part_el = ET.SubElement(root, "part", id=f"P{idx + 1}")
        sorted_evs = sorted(trk.events, key=lambda e: (e.start, e.pitch))
        ev_idx = 0

        for m_num in range(total_measures):
            m_start = m_num * beats_per_measure
            m_end = m_start + beats_per_measure
            meas_el = ET.SubElement(part_el, "measure", number=str(m_num + 1))

            if m_num == 0:
                attr = ET.SubElement(meas_el, "attributes")
                ET.SubElement(attr, "divisions").text = str(divisions)
                key_el = ET.SubElement(attr, "key")
                ET.SubElement(key_el, "fifths").text = str(fifths)
                time_el = ET.SubElement(attr, "time")
                ET.SubElement(time_el, "beats").text = str(ts.numerator)
                ET.SubElement(time_el, "beat-type").text = str(ts.denominator)
                clef_el = ET.SubElement(attr, "clef")
                if trk.clef == "bass":
                    ET.SubElement(clef_el, "sign").text = "F"
                    ET.SubElement(clef_el, "line").text = "4"
                else:
                    ET.SubElement(clef_el, "sign").text = "G"
                    ET.SubElement(clef_el, "line").text = "2"
                if idx == 0:
                    direction = ET.SubElement(meas_el, "direction", placement="above")
                    ET.SubElement(direction, "sound", tempo=f"{song.bpm_at(0.0):g}")

            cursor = m_start
            while ev_idx < len(sorted_evs) and sorted_evs[ev_idx].start < m_end - 1e-4:
                ev = sorted_evs[ev_idx]
                ev_idx += 1
                if ev.start > cursor + 1e-3:
                    rest_divs = max(1, round((ev.start - cursor) * divisions))
                    r_note = ET.SubElement(meas_el, "note")
                    ET.SubElement(r_note, "rest")
                    ET.SubElement(r_note, "duration").text = str(rest_divs)
                    cursor = ev.start

                dur_in_meas = min(ev.end, m_end) - ev.start
                n_divs = max(1, round(dur_in_meas * divisions))
                note_el = ET.SubElement(meas_el, "note")
                if abs(ev.start - cursor) < 1e-3 and ev_idx > 1 and abs(sorted_evs[ev_idx - 2].start - ev.start) < 1e-3:
                    ET.SubElement(note_el, "chord")
                pitch_el = ET.SubElement(note_el, "pitch")
                name = NOTE_NAMES_SHARP[ev.pitch % 12]
                ET.SubElement(pitch_el, "step").text = name[0]
                if "#" in name:
                    ET.SubElement(pitch_el, "alter").text = "1"
                ET.SubElement(pitch_el, "octave").text = str((ev.pitch // 12) - 1)
                ET.SubElement(note_el, "duration").text = str(n_divs)
                cursor = max(cursor, ev.start + n_divs / divisions)

            if cursor < m_end - 1e-3:
                rem_divs = max(1, round((m_end - cursor) * divisions))
                r_note = ET.SubElement(meas_el, "note")
                ET.SubElement(r_note, "rest")
                ET.SubElement(r_note, "duration").text = str(rem_divs)

    ET.indent(root, space="  ")
    xml_out = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(xml_out, encoding="utf-8")
    return xml_out
