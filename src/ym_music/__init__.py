"""YM2612 (OPN2) & YM2608 (OPNA) FM/SSG/Rhythm music maker."""

from ym_music.patches import FMPatch, OperatorParams, PRESET_PATCHES, get_patch
from ym_music.song import (
    ChannelKind,
    ChipType,
    NoteEvent,
    RhythmInstrument,
    Song,
    TempoChange,
    TimeSignature,
    Track,
)
from ym_music.theory import (
    YM2608_CLOCK,
    YM2612_CLOCK_NTSC,
    YM2612_CLOCK_PAL,
    freq_to_midi,
    freq_to_opn_fnum_block,
    freq_to_ssg_period,
    midi_to_freq,
    midi_to_note_name,
    note_to_freq,
    opn_fnum_block_to_freq,
    parse_note_name,
    ssg_period_to_freq,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "ChannelKind",
    "ChipType",
    "FMPatch",
    "NoteEvent",
    "OperatorParams",
    "PRESET_PATCHES",
    "RhythmInstrument",
    "Song",
    "TempoChange",
    "TimeSignature",
    "Track",
    "YM2608_CLOCK",
    "YM2612_CLOCK_NTSC",
    "YM2612_CLOCK_PAL",
    "freq_to_midi",
    "freq_to_opn_fnum_block",
    "freq_to_ssg_period",
    "get_patch",
    "midi_to_freq",
    "midi_to_note_name",
    "note_to_freq",
    "opn_fnum_block_to_freq",
    "parse_note_name",
    "ssg_period_to_freq",
]
