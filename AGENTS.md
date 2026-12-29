# YM2612 + YM2608 Music Maker

This repository implements the `ym-music` Python package (`src/ym_music/`) for Yamaha YM2612 (OPN2) and YM2608 (OPNA) music synthesis, MML compilation, music staff reading/processing (MusicXML/MXL, ABC, ASCII staff & tablature), `.vgm`/`.vgz` export/parsing, `.wav` rendering, low-latency `sounddevice` real-time playback, and an interactive Tkinter Grand Staff + Piano Roll GUI.

## Development Commands

- Run tests: `.\.venv\Scripts\pytest.exe`
- CLI entrypoint: `.\.venv\Scripts\ym-music.exe` or `.\.venv\Scripts\python.exe -m ym_music`
- Generated `.wav`, `.vgm`, `.vgz`, and `.png` outputs are gitignored; do not commit generated audio binaries.
