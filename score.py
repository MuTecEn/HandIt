"""Reads a score (MusicXML / .mxl / MIDI) into a flat list of notes to sign."""

from collections import Counter
from dataclasses import dataclass

from music21 import converter, repeat


@dataclass
class ScoreNote:
    index: int
    bar: str            # bar number as printed in the score
    beat: float
    step: str           # C D E F G A B -> the sign the performer has to make
    name: str           # e.g. "F#4" -> what actually sounds
    midi: int
    syllable: str       # lyric under the note ("" when it is a melisma)
    word: tuple         # all syllables of the word, e.g. ("Twin", "kle")
    word_pos: int       # which of those syllables this note sings
    melisma: bool       # True = keeps singing the previous syllable
    verse: int = 0      # line of lyrics the syllable comes from (0 = none)
    # Where it is written: part, measure, onset in quarters, octave. The same
    # note has the same place every time a repeat is played.
    source: tuple = ()


def _pick_part(score, part_index):
    parts = list(score.parts) or [score]

    if part_index is not None:
        if not 0 <= part_index < len(parts):
            raise ValueError(
                f"The score has parts 0-{len(parts) - 1}, not {part_index}."
            )
        return parts[part_index]

    # Default: the first part that has lyrics.
    for part in parts:
        if any(n.lyrics for n in part.recurse().notes):
            return part

    return parts[0]


def _lyric(note, verse):
    for lyric in note.lyrics:
        if lyric.number == verse and lyric.text and lyric.text.strip():
            return lyric
    return None


def _melody(part):
    """One note per onset: the one with a lyric, otherwise the highest."""
    onsets = {}

    for element in part.flatten().notes:
        if element.duration.isGrace or not hasattr(element, "pitches"):
            continue
        if not element.pitches:
            continue

        pitch = max(element.pitches)
        rank = (bool(element.lyrics), pitch.midi)
        best = onsets.get(element.offset)

        if best is None or rank > best[0]:
            onsets[element.offset] = (rank, element, pitch)

    return [onsets[offset][1:] for offset in sorted(onsets)]


def load_score(path, part_index=None, verse=1, default_syllable="la"):
    score = converter.parse(str(path))
    part = _pick_part(score, part_index)

    # Remember where every note is written, before repeats are played out.
    number = next((i for i, p in enumerate(score.parts) if p is part), 0)
    for i, measure in enumerate(part.getElementsByClass("Measure")):
        for element in measure.flatten().notes:
            element.editorial.source = (
                number, i, round(float(element.offset), 3)
            )

    # Play repeats out in full, so the follower can go straight through.
    try:
        part = part.expandRepeats()
    except repeat.ExpanderException:
        pass

    part = part.stripTies()

    # The second time through a repeated bar sings the next verse.
    passes = Counter()
    bar_pass = {}
    for measure in part.getElementsByClass("Measure"):
        bar_pass[measure.offset] = passes[measure.number]
        passes[measure.number] += 1

    notes = []
    word = []           # notes of the word being collected

    def close_word():
        syllables = tuple(n.syllable for n in word)
        for position, n in enumerate(word):
            n.word, n.word_pos = syllables, position
        word.clear()

    for element, pitch in _melody(part):
        measure = element.getContextByClass("Measure")
        pass_number = bar_pass.get(measure.offset, 0) if measure else 0

        lyric = _lyric(element, verse + pass_number) or _lyric(element, verse)

        note = ScoreNote(
            index=len(notes),
            bar=str(measure.measureNumberWithSuffix()) if measure else "1",
            beat=float(element.beat),
            step=pitch.step,
            name=pitch.nameWithOctave.replace("-", "b"),
            midi=int(round(pitch.ps)),
            syllable=lyric.text.strip() if lyric else "",
            word=(),
            word_pos=0,
            melisma=lyric is None,
            verse=lyric.number if lyric else 0,
            source=(
                *element.editorial.get("source", (number, -1, 0.0)),
                pitch.octave,
            ),
        )
        notes.append(note)

        if lyric is None:
            continue

        if lyric.syllabic in ("single", "begin", "composite", None):
            close_word()

        word.append(note)

        if lyric.syllabic in ("single", "end", "composite", None):
            close_word()

    close_word()

    if not notes:
        raise ValueError(f"No notes found in {path}")

    # Notes before the first lyric (or a score without any) get a filler.
    for note in notes:
        if not note.melisma:
            break
        note.melisma = False
        note.syllable = default_syllable
        note.word = (default_syllable,)

    return notes
