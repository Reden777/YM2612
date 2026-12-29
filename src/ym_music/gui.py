"""Interactive Tkinter Music Maker GUI: live Grand Staff, Piano Roll, and YM2612/YM2608 synth."""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ym_music.audio import RealtimeSynth
from ym_music.mml import song_to_mml
from ym_music.patches import PRESET_PATCHES
from ym_music.renderer import render_song, write_wav
from ym_music.song import ChannelKind, ChipType, NoteEvent, Song, TempoChange, Track
from ym_music.staff.musicxml import export_musicxml
from ym_music.staff.processor import load_score, transpose_song
from ym_music.theory import midi_to_diatonic_step, midi_to_note_name
from ym_music.vgm import export_vgm

# Channel color palette (distinct retro Mega Drive / PC-98 accents)
TRACK_COLORS: tuple[str, ...] = (
    "#38bdf8",  # FM1 cyan
    "#f472b6",  # FM2 magenta
    "#4ade80",  # FM3 emerald
    "#fbbf24",  # FM4 amber
    "#a78bfa",  # FM5 violet
    "#fb7185",  # FM6 coral
    "#2dd4bf",  # SSG1 teal
    "#facc15",  # SSG2 yellow
    "#c084fc",  # SSG3 purple
)

# QWERTY -> semitone offset from base C octave (default C4 = MIDI 60)
QWERTY_KEY_OFFSETS: dict[str, int] = {
    "a": 0,   # C
    "w": 1,   # C#
    "s": 2,   # D
    "e": 3,   # D#
    "d": 4,   # E
    "f": 5,   # F
    "t": 6,   # F#
    "g": 7,   # G
    "y": 8,   # G#
    "h": 9,   # A
    "u": 10,  # A#
    "j": 11,  # B
    "k": 12,  # C+1
    "o": 13,  # C#+1
    "l": 14,  # D+1
    "p": 15,  # D#+1
    "semicolon": 16,  # E+1
}

# Pure geometry constants for Grand Staff layout (also unit-tested headlessly!)
STAFF_LINE_GAP = 10.0  # Vertical pixels between adjacent staff lines (1 step = 5 px)
STAFF_STEP_PX = STAFF_LINE_GAP / 2.0
TREBLE_TOP_Y = 48.0    # F5 line (diatonic step +10 from C4)
BASS_TOP_Y = 148.0     # A3 line (diatonic step -2 from C4)
STAFF_LEFT_MARGIN = 76.0
PIXELS_PER_BEAT = 54.0


def staff_y_for_midi(midi: int, clef: str | None = None) -> tuple[float, str, int]:
    """Compute (y_pixel, chosen_clef, accidental) on the Grand Staff for a MIDI pitch.

    Treble staff lines (step from C4): E4=+2, G4=+4, B4=+6, D5=+8, F5=+10.
    Bass staff lines (step from C4):   G2=-10, B2=-8, D3=-6, F3=-4, A3=-2.
    """
    step, acc = midi_to_diatonic_step(midi)
    chosen = clef if clef in ("treble", "bass") else ("treble" if midi >= 60 else "bass")
    if chosen == "treble":
        y = TREBLE_TOP_Y + (10 - step) * STAFF_STEP_PX
    else:
        y = BASS_TOP_Y + (-2 - step) * STAFF_STEP_PX
    return (y, chosen, acc)


def midi_for_staff_y(y: float) -> int:
    """Convert a vertical click position on the Grand Staff to the nearest natural MIDI pitch."""
    midpoint = (TREBLE_TOP_Y + 4 * STAFF_LINE_GAP + BASS_TOP_Y) / 2.0
    if y <= midpoint:
        step = round(10 - (y - TREBLE_TOP_Y) / STAFF_STEP_PX)
    else:
        step = round(-2 - (y - BASS_TOP_Y) / STAFF_STEP_PX)
    # Convert diatonic step from C4 -> MIDI pitch
    oct_delta, deg = divmod(step, 7)
    diatonic_semi = (0, 2, 4, 5, 7, 9, 11)[deg]
    midi = 60 + oct_delta * 12 + diatonic_semi
    return max(24, min(96, midi))


def ledger_line_ys(midi: int, clef: str) -> list[float]:
    """Return Y pixel positions of ledger lines required above or below the staff."""
    step, _ = midi_to_diatonic_step(midi)
    ys: list[float] = []
    if clef == "treble":
        # Staff lines at steps 2, 4, 6, 8, 10
        if step <= 0:
            for s in range(0, step - 1, -2):
                ys.append(TREBLE_TOP_Y + (10 - s) * STAFF_STEP_PX)
        elif step >= 12:
            for s in range(12, step + 1, 2):
                ys.append(TREBLE_TOP_Y + (10 - s) * STAFF_STEP_PX)
    else:
        # Staff lines at steps -10, -8, -6, -4, -2
        if step >= 0:
            for s in range(0, step + 1, 2):
                ys.append(BASS_TOP_Y + (-2 - s) * STAFF_STEP_PX)
        elif step <= -12:
            for s in range(-12, step - 1, -2):
                ys.append(BASS_TOP_Y + (-2 - s) * STAFF_STEP_PX)
    return ys


class MusicMakerApp:
    """Interactive YM2612 + YM2608 Music Maker desktop application."""

    def __init__(
        self,
        initial_song: Song | None = None,
        chip: ChipType = ChipType.YM2612,
        a4_hz: float = 440.0,
        patch: int | str = 0,
    ) -> None:
        self.root = tk.Tk()
        self.root.title("YM2612 / YM2608 Music Maker")
        self.root.geometry("1120x740")
        self.root.configure(bg="#111827")

        if initial_song is not None:
            self.song = initial_song
            chip = initial_song.chip
            a4_hz = initial_song.a4_hz
        else:
            self.song = Song(
                title="New Composition",
                chip=chip,
                a4_hz=a4_hz,
                tempo_changes=[TempoChange(0.0, 120.0)],
                tracks=[Track(name="FM1", channel_kind=ChannelKind.FM, channel_index=0, patch=patch)],
            )

        self.synth = RealtimeSynth(chip=chip, a4_hz=a4_hz, patch=patch)
        self.audio_ok = self.synth.start()

        self.base_octave = 4
        self.held_keys: dict[str, int] = {}  # keysym -> midi
        self.active_midis: set[int] = set()
        self.insert_duration = 1.0  # Quarter note
        self.view_mode = tk.StringVar(value="split")
        self.chip_var = tk.StringVar(value=chip.value)
        self.patch_var = tk.StringVar(value=f"0: {PRESET_PATCHES[0].name}")
        self.a4_var = tk.StringVar(value=f"{a4_hz:g}")
        self.bpm_var = tk.StringVar(value=f"{self.song.bpm_at(0.0):g}")
        self.dur_var = tk.StringVar(value="Quarter (1)")
        self.status_var = tk.StringVar(
            value="Ready — Play QWERTY (A–K), click Staff/Piano to edit, or Open Score"
            if self.audio_ok
            else "Audio device unavailable — visual editor & WAV/VGM export active"
        )
        self.is_recording = False
        self._piano_rects: dict[int, int] = {}

        self._build_ui()
        self._bind_keyboard()
        self._redraw_views()
        self._tick_ui()

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # ---- Top Control Bar ----
        top = tk.Frame(self.root, bg="#1f2937", padx=8, pady=6)
        top.pack(fill=tk.X)

        def lbl(parent: tk.Widget, text: str) -> None:
            tk.Label(parent, text=text, bg="#1f2937", fg="#e5e7eb", font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(6, 2))

        lbl(top, "Chip:")
        chip_cb = ttk.Combobox(top, textvariable=self.chip_var, values=["ym2612", "ym2608"], width=9, state="readonly")
        chip_cb.pack(side=tk.LEFT, padx=2)
        chip_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_chip_changed())

        lbl(top, "Patch:")
        patch_names = [f"{i}: {p.name}" for i, p in enumerate(PRESET_PATCHES)]
        patch_cb = ttk.Combobox(top, textvariable=self.patch_var, values=patch_names, width=16, state="readonly")
        patch_cb.pack(side=tk.LEFT, padx=2)
        patch_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_patch_changed())

        lbl(top, "A4 Hz:")
        a4_entry = ttk.Entry(top, textvariable=self.a4_var, width=6)
        a4_entry.pack(side=tk.LEFT, padx=2)
        a4_entry.bind("<Return>", lambda _e: self._on_a4_changed())
        a4_entry.bind("<FocusOut>", lambda _e: self._on_a4_changed())

        lbl(top, "BPM:")
        bpm_entry = ttk.Entry(top, textvariable=self.bpm_var, width=5)
        bpm_entry.pack(side=tk.LEFT, padx=2)
        bpm_entry.bind("<Return>", lambda _e: self._on_bpm_changed())
        bpm_entry.bind("<FocusOut>", lambda _e: self._on_bpm_changed())

        lbl(top, "Note:")
        dur_cb = ttk.Combobox(
            top,
            textvariable=self.dur_var,
            values=["Whole (4)", "Half (2)", "Quarter (1)", "Eighth (0.5)", "16th (0.25)"],
            width=12,
            state="readonly",
        )
        dur_cb.pack(side=tk.LEFT, padx=2)
        dur_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_dur_changed())

        lbl(top, "View:")
        for mode_val, label in (("staff", "Staff"), ("piano_roll", "Piano Roll"), ("split", "Split")):
            tk.Radiobutton(
                top,
                text=label,
                variable=self.view_mode,
                value=mode_val,
                command=self._update_view_layout,
                bg="#1f2937",
                fg="#f9fafb",
                selectcolor="#2563eb",
                activebackground="#1f2937",
                activeforeground="#ffffff",
                indicatoron=False,
                padx=8,
                pady=2,
            ).pack(side=tk.LEFT, padx=2)

        # ---- Transport & File Bar ----
        bar2 = tk.Frame(self.root, bg="#0f172a", padx=8, pady=5)
        bar2.pack(fill=tk.X)

        def btn(text: str, cmd: object, bg: str = "#334155") -> tk.Button:
            b = tk.Button(
                bar2,
                text=text,
                command=cmd,  # type: ignore[arg-type]
                bg=bg,
                fg="#f8fafc",
                activebackground="#475569",
                activeforeground="#ffffff",
                relief=tk.FLAT,
                padx=10,
                pady=3,
                font=("Segoe UI", 9, "bold"),
            )
            b.pack(side=tk.LEFT, padx=3)
            return b

        btn("Open Score", self._open_file, "#2563eb")
        btn("Play", self._play_song, "#16a34a")
        btn("Stop", self._stop_song, "#dc2626")
        self.rec_btn = btn("Record", self._toggle_record, "#b45309")
        btn("Export VGM", self._export_vgm, "#7c3aed")
        btn("Export WAV", self._export_wav, "#0891b2")
        btn("Export MML", self._export_mml, "#334155")
        btn("Export MusicXML", self._export_musicxml, "#334155")
        btn("Oct -", lambda: self._shift_octave(-1), "#1e293b")
        btn("Oct +", lambda: self._shift_octave(1), "#1e293b")
        btn("Trans -1", lambda: self._transpose(-1), "#1e293b")
        btn("Trans +1", lambda: self._transpose(1), "#1e293b")
        btn("Clear", self._clear_song, "#475569")

        # ---- Main Visual Area (Grand Staff + Piano Roll) ----
        self.workspace = tk.Frame(self.root, bg="#111827")
        self.workspace.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        # Grand Staff panel with horizontal scrollbar
        self.staff_frame = tk.Frame(self.workspace, bg="#f8fafc", bd=1, relief=tk.SUNKEN)
        self.staff_xscroll = tk.Scrollbar(self.staff_frame, orient=tk.HORIZONTAL)
        self.staff_canvas = tk.Canvas(
            self.staff_frame,
            bg="#fdfcf7",
            height=245,
            xscrollcommand=self.staff_xscroll.set,
            highlightthickness=0,
        )
        self.staff_xscroll.config(command=self.staff_canvas.xview)
        self.staff_canvas.pack(fill=tk.BOTH, expand=True)
        self.staff_xscroll.pack(fill=tk.X)
        self.staff_canvas.bind("<Button-1>", self._on_staff_click)
        self.staff_canvas.bind("<Button-3>", self._on_staff_right_click)

        # Piano Roll panel with scrollbars
        self.roll_frame = tk.Frame(self.workspace, bg="#0b1120", bd=1, relief=tk.SUNKEN)
        self.roll_xscroll = tk.Scrollbar(self.roll_frame, orient=tk.HORIZONTAL)
        self.roll_canvas = tk.Canvas(
            self.roll_frame,
            bg="#0b1120",
            height=220,
            xscrollcommand=self.roll_xscroll.set,
            highlightthickness=0,
        )
        self.roll_xscroll.config(command=self.roll_canvas.xview)
        self.roll_canvas.pack(fill=tk.BOTH, expand=True)
        self.roll_xscroll.pack(fill=tk.X)
        self.roll_canvas.bind("<Button-1>", self._on_roll_click)
        self.roll_canvas.bind("<Button-3>", self._on_roll_right_click)

        self._update_view_layout()

        # ---- On-screen interactive 2-octave Piano Keyboard ----
        self.piano_canvas = tk.Canvas(self.root, bg="#0f172a", height=112, highlightthickness=0)
        self.piano_canvas.pack(fill=tk.X, padx=8, pady=(2, 4))
        self.piano_canvas.bind("<Configure>", lambda _e: self._draw_piano_keys())
        self.piano_canvas.bind("<ButtonPress-1>", self._on_piano_press)
        self.piano_canvas.bind("<ButtonRelease-1>", self._on_piano_release)

        # ---- Status Bar ----
        status_bar = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg="#1f2937",
            fg="#cbd5e1",
            anchor=tk.W,
            padx=10,
            pady=4,
            font=("Segoe UI", 9),
        )
        status_bar.pack(fill=tk.X)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _update_view_layout(self) -> None:
        self.staff_frame.pack_forget()
        self.roll_frame.pack_forget()
        mode = self.view_mode.get()
        if mode == "staff":
            self.staff_frame.pack(fill=tk.BOTH, expand=True)
        elif mode == "piano_roll":
            self.roll_frame.pack(fill=tk.BOTH, expand=True)
        else:
            self.staff_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 4))
            self.roll_frame.pack(fill=tk.BOTH, expand=True)
        self._redraw_views()

    def _bind_keyboard(self) -> None:
        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.bind("<KeyRelease>", self._on_key_release)

    def _on_key_press(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        if isinstance(event.widget, (tk.Entry, ttk.Entry)):
            return
        ks = event.keysym.lower()
        if ks == "escape":
            self._on_close()
            return
        if ks == "space":
            if self.synth.is_playing_song:
                self._stop_song()
            else:
                self._play_song()
            return
        if ks == "z":
            self._shift_octave(-1)
            return
        if ks == "x":
            self._shift_octave(1)
            return
        if ks in "123456" and self.synth.chip_type == ChipType.YM2608:
            self.synth.trigger_rhythm(int(ks) - 1)
            return
        if ks in QWERTY_KEY_OFFSETS and ks not in self.held_keys:
            midi = max(0, min(127, (self.base_octave + 1) * 12 + QWERTY_KEY_OFFSETS[ks]))
            self.held_keys[ks] = midi
            self.active_midis.add(midi)
            self.synth.note_on(midi, velocity=110)
            self.status_var.set(f"Playing {midi_to_note_name(midi)} (MIDI {midi}) | A4={self.synth.a4_hz:g} Hz")
            self._draw_piano_keys()
            self._redraw_views()

    def _on_key_release(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        ks = event.keysym.lower()
        if ks in self.held_keys:
            midi = self.held_keys.pop(ks)
            self.active_midis.discard(midi)
            self.synth.note_off(midi)
            self._draw_piano_keys()
            self._redraw_views()

    # ---- Control Callbacks ----

    def _on_chip_changed(self) -> None:
        chip = ChipType.YM2608 if self.chip_var.get() == "ym2608" else ChipType.YM2612
        self.song.chip = chip
        self.synth.set_chip(chip)
        self.status_var.set(f"Switched chip to {chip.value.upper()}")

    def _on_patch_changed(self) -> None:
        idx = int(self.patch_var.get().split(":", 1)[0])
        self.synth.set_patch(idx)
        if self.song.tracks:
            self.song.tracks[0].patch = idx
        self.status_var.set(f"Selected FM Patch {idx}: {PRESET_PATCHES[idx].name}")

    def _on_a4_changed(self) -> None:
        try:
            val = float(self.a4_var.get())
            if val <= 20 or val > 4000:
                raise ValueError
            self.song.a4_hz = val
            self.synth.set_a4(val)
            self.status_var.set(f"Tuning set to A4 = {val:g} Hz")
        except ValueError:
            self.a4_var.set(f"{self.song.a4_hz:g}")

    def _on_bpm_changed(self) -> None:
        try:
            val = float(self.bpm_var.get())
            if val < 20 or val > 400:
                raise ValueError
            self.song.tempo_changes = [TempoChange(0.0, val)]
            self.status_var.set(f"Tempo set to {val:g} BPM")
        except ValueError:
            self.bpm_var.set(f"{self.song.bpm_at(0.0):g}")

    def _on_dur_changed(self) -> None:
        mapping = {
            "Whole (4)": 4.0,
            "Half (2)": 2.0,
            "Quarter (1)": 1.0,
            "Eighth (0.5)": 0.5,
            "16th (0.25)": 0.25,
        }
        self.insert_duration = mapping.get(self.dur_var.get(), 1.0)

    def _shift_octave(self, delta: int) -> None:
        self.base_octave = max(1, min(6, self.base_octave + delta))
        self.status_var.set(f"Keyboard base octave: C{self.base_octave}")
        self._draw_piano_keys()

    def _transpose(self, semitones: int) -> None:
        self.song = transpose_song(self.song, semitones)
        self._redraw_views()
        self.status_var.set(f"Transposed song by {semitones:+d} semitones")

    def _clear_song(self) -> None:
        self._stop_song()
        self.song.tracks = [
            Track(
                name="FM1",
                channel_kind=ChannelKind.FM,
                channel_index=0,
                patch=self.synth.current_patch_ref,
            )
        ]
        self._redraw_views()
        self.status_var.set("Cleared score")

    # ---- Playback, Recording, and File I/O ----

    def _play_song(self) -> None:
        if not any(t.events for t in self.song.tracks):
            self.status_var.set("Nothing to play — click the staff or open a score first")
            return
        self.synth.play_song(self.song, loop=False)
        self.status_var.set(f"Playing '{self.song.title}' ({self.song.chip.value.upper()}, A4={self.song.a4_hz:g} Hz)")

    def _stop_song(self) -> None:
        self.synth.stop_song()
        self.synth.all_notes_off()
        self._redraw_views()
        self.status_var.set("Stopped")

    def _toggle_record(self) -> None:
        if not self.is_recording:
            self.is_recording = True
            self.rec_btn.config(text="Stop Rec", bg="#ef4444")
            self.synth.start_recording()
            self.status_var.set("Recording live keyboard... press Stop Rec when done")
        else:
            self.is_recording = False
            self.rec_btn.config(text="Record", bg="#b45309")
            notes = self.synth.stop_recording()
            if notes:
                self.song = self.synth.recorded_to_song(
                    bpm=self.song.bpm_at(0.0),
                    title="Live Recording",
                )
                self._redraw_views()
                self.status_var.set(f"Recorded {len(notes)} notes onto staff")
            else:
                self.status_var.set("Recording stopped (no notes captured)")

    def _open_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Open Score / MML / Staff",
            filetypes=[
                ("All Music Scores", "*.mml *.musicxml *.xml *.mxl *.abc *.staff *.tab *.txt"),
                ("MML Files", "*.mml"),
                ("MusicXML", "*.musicxml *.xml *.mxl"),
                ("ABC Notation", "*.abc"),
                ("ASCII Staff / Tab", "*.staff *.tab *.txt"),
            ],
        )
        if not path:
            return
        try:
            loaded = load_score(path)
            self.song = loaded
            self.chip_var.set(loaded.chip.value)
            self.a4_var.set(f"{loaded.a4_hz:g}")
            self.bpm_var.set(f"{loaded.bpm_at(0.0):g}")
            self.synth.set_chip(loaded.chip)
            self.synth.set_a4(loaded.a4_hz)
            self._redraw_views()
            self.status_var.set(f"Loaded {Path(path).name} ({len(loaded.tracks)} tracks)")
        except Exception as exc:
            messagebox.showerror("Open Failed", str(exc))

    def _export_vgm(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export VGM / VGZ",
            defaultextension=".vgm",
            filetypes=[("VGM Audio", "*.vgm"), ("Compressed VGZ", "*.vgz")],
        )
        if not path:
            return
        try:
            export_vgm(self.song, path=path)
            self.status_var.set(f"Exported VGM: {path}")
        except Exception as exc:
            messagebox.showerror("Export VGM Failed", str(exc))

    def _export_wav(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export WAV",
            defaultextension=".wav",
            filetypes=[("WAV Audio", "*.wav")],
        )
        if not path:
            return
        try:
            audio = render_song(self.song, sample_rate=44100)
            write_wav(path, audio, sample_rate=44100)
            self.status_var.set(f"Exported WAV: {path}")
        except Exception as exc:
            messagebox.showerror("Export WAV Failed", str(exc))

    def _export_mml(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export MML",
            defaultextension=".mml",
            filetypes=[("MML", "*.mml")],
        )
        if not path:
            return
        Path(path).write_text(song_to_mml(self.song), encoding="utf-8")
        self.status_var.set(f"Exported MML: {path}")

    def _export_musicxml(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export MusicXML",
            defaultextension=".musicxml",
            filetypes=[("MusicXML", "*.musicxml"), ("XML", "*.xml")],
        )
        if not path:
            return
        export_musicxml(self.song, path=path)
        self.status_var.set(f"Exported MusicXML: {path}")

    # ---- Direct Canvas Editing (Staff & Piano Roll) ----

    def _ensure_edit_track(self) -> Track:
        for t in self.song.tracks:
            if t.channel_kind == ChannelKind.FM:
                return t
        t = Track(name="FM1", channel_kind=ChannelKind.FM, channel_index=0, patch=self.synth.current_patch_ref)
        self.song.tracks.insert(0, t)
        return t

    def _audition_brief(self, midi: int) -> None:
        self.synth.note_on(midi, velocity=105)
        self.root.after(260, lambda m=midi: self.synth.note_off(m))

    def _on_staff_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        cx = self.staff_canvas.canvasx(event.x)
        cy = self.staff_canvas.canvasy(event.y)
        if cx < STAFF_LEFT_MARGIN:
            return
        beat = max(0.0, round(((cx - STAFF_LEFT_MARGIN) / PIXELS_PER_BEAT) * 2.0) / 2.0)
        midi = midi_for_staff_y(cy)
        trk = self._ensure_edit_track()
        trk.events.append(NoteEvent(start=beat, duration=self.insert_duration, pitch=midi, velocity=104))
        trk.sort_events()
        self._audition_brief(midi)
        self._redraw_views()
        self.status_var.set(f"Added {midi_to_note_name(midi)} at beat {beat:g}")

    def _on_staff_right_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        cx = self.staff_canvas.canvasx(event.x)
        cy = self.staff_canvas.canvasy(event.y)
        best: tuple[float, Track, NoteEvent] | None = None
        for trk in self.song.tracks:
            if trk.channel_kind not in (ChannelKind.FM, ChannelKind.SSG):
                continue
            for ev in trk.events:
                nx = STAFF_LEFT_MARGIN + ev.start * PIXELS_PER_BEAT
                ny, _, _ = staff_y_for_midi(ev.pitch)
                dist = ((cx - nx) ** 2 + (cy - ny) ** 2) ** 0.5
                if dist < 18.0 and (best is None or dist < best[0]):
                    best = (dist, trk, ev)
        if best is not None:
            best[1].events.remove(best[2])
            self._redraw_views()
            self.status_var.set(f"Removed {midi_to_note_name(best[2].pitch)}")

    def _on_roll_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        cx = self.roll_canvas.canvasx(event.x)
        cy = self.roll_canvas.canvasy(event.y)
        if cx < STAFF_LEFT_MARGIN:
            return
        row_h = 8.0
        top_midi = 84  # C6
        midi = max(24, min(96, int(top_midi - (cy // row_h))))
        beat = max(0.0, round(((cx - STAFF_LEFT_MARGIN) / PIXELS_PER_BEAT) * 4.0) / 4.0)
        trk = self._ensure_edit_track()
        trk.events.append(NoteEvent(start=beat, duration=self.insert_duration, pitch=midi, velocity=104))
        trk.sort_events()
        self._audition_brief(midi)
        self._redraw_views()

    def _on_roll_right_click(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        cx = self.roll_canvas.canvasx(event.x)
        cy = self.roll_canvas.canvasy(event.y)
        row_h = 8.0
        top_midi = 84
        click_beat = (cx - STAFF_LEFT_MARGIN) / PIXELS_PER_BEAT
        click_midi = int(top_midi - (cy // row_h))
        for trk in self.song.tracks:
            for ev in list(trk.events):
                if ev.pitch == click_midi and ev.start <= click_beat <= ev.end:
                    trk.events.remove(ev)
                    self._redraw_views()
                    return

    # ---- Rendering: Grand Staff, Piano Roll, and On-Screen Piano ----

    def _redraw_views(self) -> None:
        play_beat = self.song.seconds_to_beat(self.synth.playback_seconds) if self.synth.is_playing_song else None
        self._draw_grand_staff(play_beat)
        self._draw_piano_roll(play_beat)

    def _draw_grand_staff(self, play_beat: float | None) -> None:
        c = self.staff_canvas
        c.delete("all")
        total_beats = max(16.0, self.song.total_beats() + 4.0)
        width = max(1080.0, STAFF_LEFT_MARGIN + total_beats * PIXELS_PER_BEAT + 60.0)
        c.configure(scrollregion=(0, 0, width, 240))

        # Staff title + key/time signature banner
        c.create_text(
            14, 14,
            text=f"{self.song.title}  |  Key: {self.song.key_signature}  |  {self.song.bpm_at(0.0):g} BPM  |  {self.song.chip.value.upper()}",
            anchor=tk.W,
            fill="#334155",
            font=("Segoe UI", 9, "bold"),
        )

        # Draw 5 Treble lines & 5 Bass lines
        for i in range(5):
            ty = TREBLE_TOP_Y + i * STAFF_LINE_GAP
            by = BASS_TOP_Y + i * STAFF_LINE_GAP
            c.create_line(24, ty, width - 20, ty, fill="#64748b", width=1)
            c.create_line(24, by, width - 20, by, fill="#64748b", width=1)

        # Grand-staff left vertical bracket
        c.create_line(24, TREBLE_TOP_Y, 24, BASS_TOP_Y + 4 * STAFF_LINE_GAP, fill="#1e293b", width=3)

        # Clef symbols (clean readable G / F clef badges)
        c.create_text(44, TREBLE_TOP_Y + 2 * STAFF_LINE_GAP, text="𝄞", fill="#0f172a", font=("Segoe UI Symbol", 28))
        c.create_text(44, BASS_TOP_Y + 1.8 * STAFF_LINE_GAP, text="𝄢", fill="#0f172a", font=("Segoe UI Symbol", 24))

        # Measure bar lines (every 4 beats)
        ts = self.song.time_signatures[0] if self.song.time_signatures else None
        bar_beats = (ts.numerator * (4.0 / ts.denominator)) if ts else 4.0
        b = 0.0
        bar_num = 1
        while b <= total_beats:
            x = STAFF_LEFT_MARGIN + b * PIXELS_PER_BEAT
            c.create_line(x, TREBLE_TOP_Y, x, BASS_TOP_Y + 4 * STAFF_LINE_GAP, fill="#cbd5e1", width=1)
            c.create_text(x + 3, TREBLE_TOP_Y - 12, text=str(bar_num), anchor=tk.W, fill="#94a3b8", font=("Segoe UI", 8))
            b += bar_beats
            bar_num += 1

        # Draw Song notes on the Grand Staff
        for t_idx, trk in enumerate(self.song.tracks):
            if trk.channel_kind not in (ChannelKind.FM, ChannelKind.SSG):
                continue
            color = TRACK_COLORS[t_idx % len(TRACK_COLORS)]
            for ev in trk.events:
                x = STAFF_LEFT_MARGIN + ev.start * PIXELS_PER_BEAT
                y, clef, acc = staff_y_for_midi(ev.pitch)
                is_sounding = play_beat is not None and ev.start <= play_beat <= ev.end
                fill_col = "#ef4444" if is_sounding else color

                # Ledger lines
                for ly in ledger_line_ys(ev.pitch, clef):
                    c.create_line(x - 9, ly, x + 9, ly, fill="#475569", width=1)

                # Accidental
                if acc != 0:
                    c.create_text(
                        x - 11, y,
                        text="♯" if acc > 0 else "♭",
                        fill="#0f172a",
                        font=("Segoe UI Symbol", 11, "bold"),
                    )

                # Notehead (hollow for half/whole, filled for quarter/eighth/16th)
                is_hollow = ev.duration >= 1.75
                c.create_oval(
                    x - 5.5, y - 4.0, x + 5.5, y + 4.0,
                    fill="#fdfcf7" if is_hollow else fill_col,
                    outline="#0f172a" if not is_sounding else "#b91c1c",
                    width=1.8 if is_hollow else 1.2,
                )

                # Stem & flag (omit stem for whole notes)
                if ev.duration < 3.5:
                    mid_y = (TREBLE_TOP_Y + 2 * STAFF_LINE_GAP) if clef == "treble" else (BASS_TOP_Y + 2 * STAFF_LINE_GAP)
                    stem_up = y >= mid_y
                    sx = x + 5.0 if stem_up else x - 5.0
                    sy2 = y - 26.0 if stem_up else y + 26.0
                    c.create_line(sx, y, sx, sy2, fill="#0f172a", width=1.4)
                    if ev.duration <= 0.65:
                        flag_dir = 8.0 if stem_up else -8.0
                        c.create_line(sx, sy2, sx + 7.0, sy2 + flag_dir, fill="#0f172a", width=1.6)
                    if ev.duration <= 0.32:
                        flag_dir = 8.0 if stem_up else -8.0
                        c.create_line(sx, sy2 + (5 if stem_up else -5), sx + 7.0, sy2 + flag_dir + (5 if stem_up else -5), fill="#0f172a", width=1.6)

        # Highlight currently held live keyboard notes at left preview column
        for midi in sorted(self.active_midis):
            x = STAFF_LEFT_MARGIN - 12.0
            y, clef, acc = staff_y_for_midi(midi)
            for ly in ledger_line_ys(midi, clef):
                c.create_line(x - 8, ly, x + 8, ly, fill="#dc2626", width=1.5)
            if acc != 0:
                c.create_text(x - 10, y, text="♯" if acc > 0 else "♭", fill="#dc2626", font=("Segoe UI Symbol", 11, "bold"))
            c.create_oval(x - 6, y - 4.5, x + 6, y + 4.5, fill="#ef4444", outline="#7f1d1d", width=1.5)

        # Animated Playhead
        if play_beat is not None:
            px = STAFF_LEFT_MARGIN + play_beat * PIXELS_PER_BEAT
            c.create_line(px, 24, px, 224, fill="#ef4444", width=2)

    def _draw_piano_roll(self, play_beat: float | None) -> None:
        c = self.roll_canvas
        c.delete("all")
        total_beats = max(16.0, self.song.total_beats() + 4.0)
        width = max(1080.0, STAFF_LEFT_MARGIN + total_beats * PIXELS_PER_BEAT + 60.0)
        row_h = 8.0
        top_midi = 84  # C6
        bot_midi = 36  # C2
        height = (top_midi - bot_midi + 1) * row_h
        c.configure(scrollregion=(0, 0, width, height))

        black_pcs = {1, 3, 6, 8, 10}
        for m in range(bot_midi, top_midi + 1):
            y0 = (top_midi - m) * row_h
            is_blk = (m % 12) in black_pcs
            c.create_rectangle(
                STAFF_LEFT_MARGIN, y0, width, y0 + row_h,
                fill="#0f172a" if is_blk else "#1e293b",
                outline="#111827",
            )
            if m % 12 == 0:
                c.create_text(STAFF_LEFT_MARGIN - 6, y0 + row_h / 2, text=midi_to_note_name(m), anchor=tk.E, fill="#94a3b8", font=("Segoe UI", 7))

        # Beat & measure grid lines
        for b in range(int(total_beats) + 1):
            x = STAFF_LEFT_MARGIN + b * PIXELS_PER_BEAT
            col = "#475569" if (b % 4 == 0) else "#1e293b"
            c.create_line(x, 0, x, height, fill=col, width=1)

        # Note rectangles
        for t_idx, trk in enumerate(self.song.tracks):
            if trk.channel_kind not in (ChannelKind.FM, ChannelKind.SSG):
                continue
            color = TRACK_COLORS[t_idx % len(TRACK_COLORS)]
            for ev in trk.events:
                if not (bot_midi <= ev.pitch <= top_midi):
                    continue
                x0 = STAFF_LEFT_MARGIN + ev.start * PIXELS_PER_BEAT
                x1 = max(x0 + 6.0, STAFF_LEFT_MARGIN + ev.end * PIXELS_PER_BEAT)
                y0 = (top_midi - ev.pitch) * row_h + 1
                is_sounding = play_beat is not None and ev.start <= play_beat <= ev.end
                c.create_rectangle(
                    x0, y0, x1, y0 + row_h - 1,
                    fill="#f87171" if is_sounding else color,
                    outline="#0f172a",
                )

        if play_beat is not None:
            px = STAFF_LEFT_MARGIN + play_beat * PIXELS_PER_BEAT
            c.create_line(px, 0, px, height, fill="#ef4444", width=2)

    def _draw_piano_keys(self) -> None:
        c = self.piano_canvas
        c.delete("all")
        self._piano_rects.clear()
        w = max(600, c.winfo_width())
        h = max(90, c.winfo_height())

        start_midi = (self.base_octave + 1) * 12  # C of base_octave
        white_offsets = [0, 2, 4, 5, 7, 9, 11, 12, 14, 16, 17, 19, 21, 23, 24]
        black_specs = [
            (1, 0.7), (3, 1.7), (6, 3.7), (8, 4.7), (10, 5.7),
            (13, 7.7), (15, 8.7), (18, 10.7), (20, 11.7), (22, 12.7),
        ]
        hint_by_off = {off: k.upper() if len(k) == 1 else ";" for k, off in QWERTY_KEY_OFFSETS.items()}

        key_w = w / len(white_offsets)
        # White keys
        for i, off in enumerate(white_offsets):
            midi = start_midi + off
            x0 = i * key_w
            active = midi in self.active_midis
            rid = c.create_rectangle(
                x0, 0, x0 + key_w, h - 2,
                fill="#38bdf8" if active else "#f8fafc",
                outline="#334155",
                tags=(f"midi_{midi}", "white_key"),
            )
            self._piano_rects[rid] = midi
            c.create_text(x0 + key_w / 2, h - 14, text=midi_to_note_name(midi), fill="#334155", font=("Segoe UI", 8))
            if off in hint_by_off:
                c.create_text(x0 + key_w / 2, h - 30, text=hint_by_off[off], fill="#64748b", font=("Segoe UI", 8, "bold"))

        # Black keys on top
        bw = key_w * 0.62
        bh = h * 0.60
        for off, pos in black_specs:
            midi = start_midi + off
            x0 = pos * key_w
            active = midi in self.active_midis
            rid = c.create_rectangle(
                x0, 0, x0 + bw, bh,
                fill="#f472b6" if active else "#0f172a",
                outline="#334155",
                tags=(f"midi_{midi}", "black_key"),
            )
            self._piano_rects[rid] = midi
            if off in hint_by_off:
                c.create_text(x0 + bw / 2, bh - 12, text=hint_by_off[off], fill="#e2e8f0", font=("Segoe UI", 7, "bold"))

    def _on_piano_press(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        items = self.piano_canvas.find_overlapping(event.x, event.y, event.x, event.y)
        # Prefer black keys drawn on top (higher canvas item ID)
        for item in reversed(items):
            if item in self._piano_rects:
                midi = self._piano_rects[item]
                self._mouse_midi = midi
                self.active_midis.add(midi)
                self.synth.note_on(midi, velocity=110)
                self._draw_piano_keys()
                self._redraw_views()
                return

    def _on_piano_release(self, _event: tk.Event) -> None:  # type: ignore[type-arg]
        midi = getattr(self, "_mouse_midi", None)
        if midi is not None:
            self._mouse_midi = None
            self.active_midis.discard(midi)
            self.synth.note_off(midi)
            self._draw_piano_keys()
            self._redraw_views()

    def _tick_ui(self) -> None:
        if self.synth.is_playing_song:
            self._redraw_views()
        self.root.after(40, self._tick_ui)

    def _on_close(self) -> None:
        self.synth.stop()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def launch_gui(
    initial_song: Song | None = None,
    chip: ChipType = ChipType.YM2612,
    a4_hz: float = 440.0,
    patch: int | str = 0,
) -> None:
    """Launch the interactive YM2612 / YM2608 Music Maker GUI."""
    app = MusicMakerApp(initial_song=initial_song, chip=chip, a4_hz=a4_hz, patch=patch)
    app.run()
