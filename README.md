# YM2612 & YM2608 Music Maker (`ym-music`)

A Python music maker and register-level synthesizer for the **Yamaha YM2612 (OPN2 — Sega Mega Drive / Genesis)** and **Yamaha YM2608 (OPNA — NEC PC-9801)**. Compose with an interactive Grand Staff & Piano Roll GUI, write MML, import/process music staves (MusicXML, ABC, ASCII staff & tablature), play live with low-latency stereo audio, and export hardware-accurate `.vgm` / `.vgz` and `.wav` files.

## Features

- **Authentic YM2612 (OPN2) & YM2608 (OPNA) Emulation**
  - **6 FM channels × 4 operators** with all **8 Yamaha routing algorithms (0–7)**
  - **Operator 1 two-sample-averaged self-feedback (FB 0–7)**
  - **Per-operator hardware envelope generators**: `TL`, `AR`, `D1R`, `D2R/SR`, `SL/D1L`, `RR`, `RS/KS`, `DT1`, `MUL` (including `0 = 0.5×`), `SSG-EG`, and global **LFO** (AM/FM vibrato)
  - **Stereo L/R panning** per channel (`0xB4..0xB6`) and Channel 3 Special Mode (`0x27`)
  - **YM2612**: 9-bit per-channel DAC quantization (+ optional discrete ladder effect) and **Channel 6 8-bit PCM DAC mode** (`0x2A`/`0x2B`)
  - **YM2608**: 6-channel FM unlock (`0x29`), **3-channel SSG (AY-3-8910 / YM2149)** with 17-bit LFSR noise & 16-shape hardware envelopes, **6-channel RSS Rhythm** (`BD`, `SD`, `TOP`, `HH`, `TOM`, `RIM`), and ADPCM-B interface
  - **16 built-in 4-operator FM presets** (`e_piano`, `brass`, `slap_bass`, `fm_lead`, `strings`, `organ`, `guitar`, `dist_guitar`, `bell`, `flute`, `harpsichord`, `marimba`, `sub_bass`, `fm_square`, `metallic`, `sine`) plus custom patch definitions
- **Low-Latency Real-Time Audio (`sounddevice`)**
  - Continuous stereo `float32` audio callback with persistent operator phase accumulators and lock-free command dispatch (eliminating the legacy `pygame.mixer` byte-format, phase-reset, and overlapping-chunk screech)
  - 6-voice polyphonic keyboard allocation and live performance recording
- **Interactive Grand Staff + Piano Roll GUI**
  - Treble & bass grand staff with clefs, bar lines, ledger lines, accidentals, note stems/flags, and animated playback cursor
  - Toggleable **Grand Staff**, **Piano Roll**, or **Split** view
  - Click directly on the staff or piano roll to add/remove notes, play live on QWERTY (`A`–`K`, `Z`/`X` octave shift, `1`–`6` YM2608 drums) or the on-screen keyboard, switch chips/patches/A4 tuning, record live, and export to `.vgm`, `.vgz`, `.wav`, `.mml`, or `.musicxml`
- **Music Staff Reading, Processing & Conversion**
  - **MusicXML** (`.musicxml`, `.xml`, compressed `.mxl`) reader & writer
  - **ABC Notation** (`.abc`) reader & writer
  - **ASCII 5-line music staff & 4–6 string tablature** (`.staff`, `.tab`) reader & terminal renderer
  - Score processing: transpose, quantize, tempo scaling, chip range clamping, and automatic polyphonic chord voice-splitting across YM2612/YM2608 channels
- **MML (Music Macro Language)**
  - Multi-track FM (`A`–`F`), SSG (`G`–`I`), Rhythm (`R`), and DAC (`D`), custom `@N = { ... }` patches, loops `[ ... : ... ]N`, VGM loop point `L`, chords `{c e g}`, ties `&`, pan, detune, and arbitrary `#a4` tuning
- **Spec-Compliant VGM / VGZ v1.61 Exporter & Parser**
  - Writes hardware-accurate YM2612 (`0x52`/`0x53`, PCM data bank `0x67` + `0x8n`) and YM2608 (`0x56`/`0x57`) streams with GD3 UTF-16LE metadata and loop offsets

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev]"
```

## Quick Start (CLI & GUI)

```powershell
# Launch the interactive Grand Staff + Piano Roll synth GUI
ym-music gui
ym-music gui examples/prelude.musicxml

# Play any MML, MusicXML, ABC, ASCII staff/tab, or VGM/VGZ file live
ym-music play examples/megadrive_zone.mml
ym-music play examples/pc98_breeze.mml

# Export to hardware-accurate .vgm / .vgz (playable in Furnace, VGMPlay, Mega Drive / PC-98)
ym-music vgm examples/megadrive_zone.mml -o megadrive_zone.vgm
ym-music vgm examples/pc98_breeze.mml -o pc98_breeze.vgz

# Render any score or .vgm/.vgz file to stereo 16-bit WAV
ym-music render examples/prelude.musicxml -o prelude.wav
ym-music render examples/bassline.tab --chip ym2612 -o bassline.wav

# Synthesize notes with custom A4 tuning (replaces legacy 2fm/3fm/4_639 scripts)
ym-music note C4 E4 G4 C5 --patch brass --a4 440 -o c_major.wav
ym-music note C4 E4 G4 C5 --patch e_piano --a4 444 -o c_major_444.wav
ym-music note A4 --patch sine --a4 639 --chip ym2608 --vgm a4_639.vgm

# Convert between MusicXML, MML, ABC, ASCII staff, and VGM
ym-music convert examples/prelude.musicxml --split-polyphony -o prelude.mml
ym-music convert examples/harbor_breeze.abc --transpose 2 -o transposed.musicxml

# Inspect a score (with ASCII staff preview) or VGM/VGZ binary, or list FM presets
ym-music info examples/melody.staff --staff
ym-music presets
```

## Running Tests

```powershell
pytest
```

## License

[0BSD](LICENSE)
