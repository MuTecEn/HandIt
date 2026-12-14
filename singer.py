"""Sings syllables on given pitches.

eSpeak NG speaks every word of the lyrics once and reports where each phoneme
starts. The word is cut into the syllables of the score, and the WORLD vocoder
re-synthesises each syllable on the pitch of its note, with a vowel that can be
held for as long as the performer holds the sign.

Everything is rendered before the performance starts, so triggering a syllable
only means starting to play a buffer.
"""

import ctypes
import threading
import unicodedata

import espeakng_loader
import numpy as np
import pyworld
import sounddevice as sd
from scipy.signal import resample_poly

SAMPLE_RATE = 44100

FRAME_MS = 5.0                  # WORLD analysis frame
VIBRATO_FRAMES = 36             # one vibrato cycle = 180 ms
VIBRATO_CENTS = 25
VIBRATO_DELAY = 60              # frames before the vibrato fades in
LOOP_CYCLES = 12                # vibrato cycles in the looped part of a vowel

VOWELS = set("aeiouyæøœɶɑɒɔəɘɚɛɜɝɞɐɪɨʉʊʌɤɯɵʏᵻ")
LIQUIDS = set("lrɹɾwj")


# ----------------------------------------------------------------- speaking

class _EventId(ctypes.Union):
    _fields_ = [
        ("number", ctypes.c_int),
        ("name", ctypes.c_char_p),
        ("string", ctypes.c_char * 8),
    ]


class _Event(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("unique_identifier", ctypes.c_uint),
        ("text_position", ctypes.c_int),
        ("length", ctypes.c_int),
        ("audio_position", ctypes.c_int),
        ("sample", ctypes.c_int),
        ("user_data", ctypes.c_void_p),
        ("id", _EventId),
    ]


class Speaker:
    """Minimal eSpeak NG binding: text -> audio + phoneme start times."""

    PHONEME_EVENT = 7
    RATE, PITCH_RANGE = 1, 4    # espeak_PARAMETER values

    def __init__(self, voice):
        self._lib = ctypes.CDLL(espeakng_loader.get_library_path())

        # 2 = synchronous, return the audio; 1|2 = IPA phoneme events
        self.sample_rate = self._lib.espeak_Initialize(
            2, 0, espeakng_loader.get_data_path().encode(), 1 | 2
        )
        if self.sample_rate <= 0:
            raise RuntimeError("Could not start eSpeak NG.")

        if self._lib.espeak_SetVoiceByName(voice.encode()) != 0:
            raise ValueError(f"eSpeak NG has no voice called '{voice}'.")

        self._lib.espeak_SetParameter(self.RATE, 140, 0)
        self._lib.espeak_SetParameter(self.PITCH_RANGE, 0, 0)

        callback_type = ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_short),
            ctypes.c_int,
            ctypes.POINTER(_Event),
        )
        self._callback = callback_type(self._receive)   # keep a reference
        self._lib.espeak_SetSynthCallback(self._callback)

    def _receive(self, samples, count, events):
        if samples and count > 0:
            self._audio.append(
                np.ctypeslib.as_array(samples, (count,)).copy()
            )
        i = 0
        while events[i].type:
            if events[i].type == self.PHONEME_EVENT:
                name = events[i].id.string.decode("utf-8", "ignore")
                self._phonemes.append((events[i].sample, name.strip("ˈˌ")))
            i += 1
        return 0

    def speak(self, text):
        """Returns (audio, [(start, end, phoneme), ...]), times in samples."""
        self._audio, self._phonemes = [], []

        data = text.encode("utf-8")
        self._lib.espeak_Synth(data, len(data) + 1, 0, 1, 0, 1, None, None)
        self._lib.espeak_Synchronize()

        if not self._audio:
            return np.zeros(0), []

        audio = np.concatenate(self._audio).astype(np.float64) / 32768
        starts = [start for start, _ in self._phonemes] + [len(audio)]
        phonemes = [
            (start, end, name)
            for (start, name), end in zip(self._phonemes, starts[1:])
            if name and end > start
        ]
        return audio, phonemes


# --------------------------------------------------------------- syllables

def is_vowel(phoneme):
    return phoneme[:1] in VOWELS


def split_syllables(phonemes, count):
    """Group phonemes into `count` syllables, or None if they don't fit.

    Returns [(first, vowel, last), ...] as indices into `phonemes`.
    """
    vowels = [i for i, p in enumerate(phonemes) if is_vowel(p[2])]
    if len(vowels) != count:
        return None

    starts = [0]
    for left, right in zip(vowels, vowels[1:]):
        consonants = right - left - 1
        onset = min(consonants, 1)
        # "chil-dren": a stop + liquid pair belongs to the next syllable
        if (
            consonants >= 2
            and phonemes[right - 1][2][0] in LIQUIDS
            and phonemes[right - 2][2][0] in set("pbtdkgɡfvθ")
        ):
            onset = 2
        starts.append(right - onset)

    ends = starts[1:] + [len(phonemes)]
    return [(s, v, e - 1) for s, v, e in zip(starts, vowels, ends)]


def clean(text):
    """Keep only what should be pronounced."""
    text = text.replace("’", "'").replace("‿", " ").replace(" ", " ")
    kept = (
        c for c in text
        if c in "' " or unicodedata.category(c)[0] in "LM"
    )
    return "".join(kept).strip().lower()


class Singer:
    """Renders score notes to playable, holdable sounds."""

    def __init__(self, voice, pronunciation=None, default_syllable="la"):
        self._speaker = Speaker(voice)
        language = voice.split("-")[0].split("+")[0]
        self._pronunciation = (pronunciation or {}).get(language, {})
        self._default = default_syllable
        self._words = {}
        self._sounds = {}

    def render(self, note, sung_note, has_continuation):
        """Sound for `note`.

        sung_note         the note that carries the syllable (differs from
                          `note` in a melisma)
        has_continuation  the next note keeps singing this syllable, so the
                          closing consonants have to wait
        """
        key = (
            sung_note.word, sung_note.word_pos,
            note.midi, note.melisma, has_continuation,
        )
        if key not in self._sounds:
            frames = self._syllable(sung_note.word, sung_note.word_pos)
            self._sounds[key] = Sound.build(
                frames, note.midi, self._speaker.sample_rate,
                with_onset=not note.melisma,
                with_coda=not has_continuation,
            )
        return self._sounds[key]

    def _syllable(self, word, position):
        whole = self._analyse(tuple(clean(s) for s in word))
        if whole is not None:
            return whole[position]

        # The pronunciation has a different number of syllables than the score
        # writes, so speak this syllable on its own.
        alone = self._analyse((clean(word[position]),), force=True)
        return alone[0]

    def _analyse(self, syllables, force=False):
        key = (syllables, force)
        if key not in self._words:
            self._words[key] = self._analyse_uncached(syllables, force)
        return self._words[key]

    def _analyse_uncached(self, syllables, force):
        text = "".join(syllables)
        text = self._pronunciation.get(text, text)
        audio, phonemes = self._speaker.speak(text) if text else (None, [])

        if force and not any(is_vowel(p[2]) for p in phonemes):
            audio, phonemes = self._speaker.speak(self._default)

        groups = split_syllables(phonemes, len(syllables))

        if groups is None:
            if not force:
                return None
            # Several vowels on one note: hold the last one.
            last = max(i for i, p in enumerate(phonemes) if is_vowel(p[2]))
            groups = [(0, last, len(phonemes) - 1)]

        rate = self._speaker.sample_rate
        f0, times = pyworld.harvest(
            audio, rate, f0_floor=70, f0_ceil=500, frame_period=FRAME_MS
        )
        envelope = pyworld.cheaptrick(audio, f0, times, rate)
        aperiodicity = pyworld.d4c(audio, f0, times, rate)

        def frame(sample):
            return min(int(round(sample / rate * 1000 / FRAME_MS)), len(f0))

        return [
            Syllable(
                f0, envelope, aperiodicity,
                start=frame(phonemes[first][0]),
                vowel_start=frame(phonemes[vowel][0]),
                vowel_end=frame(phonemes[vowel][1]),
                end=frame(phonemes[last][1]),
            )
            for first, vowel, last in groups
        ]


class Syllable:
    """WORLD frames of one spoken syllable, and where its vowel can be held."""

    def __init__(self, f0, envelope, aperiodicity,
                 start, vowel_start, vowel_end, end):
        self.voiced = f0 > 0
        self.aperiodicity = aperiodicity

        # Hold the early part of the vowel: in a diphthong ("sky") or before
        # an r ("star") the glide is then saved for the release.
        length = vowel_end - vowel_start
        hold_start = vowel_start + int(0.30 * length)
        hold_end = max(hold_start + 2, vowel_start + int(0.50 * length))

        self.onset = np.arange(start, hold_start)
        self.hold = np.arange(hold_start, min(hold_end, len(f0)))

        # Same loudness in every held frame, or the loop would throb.
        energy = envelope[self.hold].sum(axis=1, keepdims=True)
        self.envelope = envelope.copy()
        self.envelope[self.hold] *= energy[0] / energy

        # Shorten the rest of the vowel to at most 100 ms, keep consonants.
        rest = vowel_end - hold_end
        glide = np.linspace(
            hold_end, vowel_end - 1, max(1, min(rest, 20))
        ).round().astype(int)
        self.coda = np.concatenate([glide, np.arange(vowel_end, end)])
        self.coda = np.clip(self.coda, 0, len(f0) - 1)


# ------------------------------------------------------------------ sounds

class Sound:
    """`body` is played up to loop_end, then loops; `tail` is the release."""

    def __init__(self, body, loop_start, loop_end, tail):
        self.body = body
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.tail = tail

    @classmethod
    def build(cls, syllable, midi, rate, with_onset, with_coda):
        pitch = 440.0 * 2 ** ((midi - 69) / 12)
        loop_frames = VIBRATO_FRAMES * LOOP_CYCLES
        steady = 2 * VIBRATO_DELAY
        spare = 30                          # overlap used to close the loop

        onset = syllable.onset if with_onset else syllable.onset[:0]

        # Wander slowly back and forth inside the held part of the vowel, in
        # a whole number of sweeps per loop, so that it doesn't sound frozen.
        held = np.arange(steady + loop_frames + spare)
        sweep = 0.5 - 0.5 * np.cos(2 * np.pi * held * 3 / loop_frames)
        hold = syllable.hold[
            (sweep * (len(syllable.hold) - 1)).round().astype(int)
        ]

        depth = np.clip((held - VIBRATO_DELAY) / VIBRATO_DELAY, 0, 1)
        cents = VIBRATO_CENTS * depth * np.sin(
            2 * np.pi * held / VIBRATO_FRAMES
        )

        frames = np.concatenate([onset, hold])
        f0 = np.concatenate([
            np.where(syllable.voiced[onset], pitch, 0.0),
            pitch * 2 ** (cents / 1200),
        ])
        body = cls._synthesise(syllable, frames, f0, rate)

        scale = SAMPLE_RATE / 1000 * FRAME_MS
        hold_at = int(len(onset) * scale)
        loop_start = int((len(onset) + steady) * scale)
        loop_end = loop_start + int(loop_frames * scale)

        level = np.sqrt(np.mean(body[hold_at:loop_end] ** 2)) + 1e-9
        body = body / level * 0.12

        body, loop_end = cls._close_loop(body, loop_start, loop_end, pitch)

        fade = int(0.005 * SAMPLE_RATE)
        body[:fade] *= np.linspace(0, 1, fade)

        if with_coda and len(syllable.coda):
            coda = syllable.coda
            tail_f0 = np.where(syllable.voiced[coda], pitch, 0.0)
            tail = cls._synthesise(syllable, coda, tail_f0, rate) / level * 0.12
        else:
            tail = np.zeros(0)

        fade = min(len(tail), int(0.03 * SAMPLE_RATE))
        if fade:
            tail[-fade:] *= np.linspace(1, 0, fade)

        return cls(
            body.astype(np.float32), loop_start, loop_end,
            tail.astype(np.float32),
        )

    @staticmethod
    def _synthesise(syllable, frames, f0, rate):
        audio = pyworld.synthesize(
            np.ascontiguousarray(f0, dtype=np.float64),
            np.ascontiguousarray(syllable.envelope[frames]),
            np.ascontiguousarray(syllable.aperiodicity[frames]),
            rate, FRAME_MS,
        )
        return resample_poly(audio, SAMPLE_RATE, rate)

    @staticmethod
    def _close_loop(body, loop_start, loop_end, pitch):
        """Make the jump from loop_end back to loop_start inaudible."""
        overlap = int(0.04 * SAMPLE_RATE)
        target = body[loop_start:loop_start + overlap]

        # Choose the loop end where the waveforms line up best.
        shifts = range(int(SAMPLE_RATE / pitch) + 1)
        best = max(
            shifts,
            key=lambda s: np.dot(
                target, body[loop_end + s:loop_end + s + overlap]
            ),
        )
        loop_end += best

        # body[loop_end:] fades into the start of the loop; playback then
        # continues right after the overlap.
        fade = np.linspace(0, 1, overlap)
        end = loop_end + overlap
        body = body[:end].copy()
        body[loop_end:end] = body[loop_end:end] * (1 - fade) + target * fade
        return body, end


class _Voice:

    def __init__(self, sound):
        self.sound = sound
        self.loop_length = (
            sound.loop_end - sound.loop_start - int(0.04 * SAMPLE_RATE)
        )
        self.position = 0
        self.fade_left = None       # samples left in the fade-out
        self.tail_position = None
        self.done = False


class Mixer:
    """Plays one syllable at a time, letting the previous one finish."""

    FADE = int(0.03 * SAMPLE_RATE)

    def __init__(self, gain=1.0):
        self._gain = gain
        self._voices = []
        self._lock = threading.Lock()
        self._stream = None

    # ---- control (called from the camera loop)

    def open(self):
        options = {}
        # On Windows, WASAPI answers much faster than the default driver.
        for api in sd.query_hostapis():
            if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
                options = {
                    "device": api["default_output_device"],
                    "extra_settings": sd.WasapiSettings(auto_convert=True),
                }
        self._stream = sd.OutputStream(
            samplerate=SAMPLE_RATE, channels=2, dtype="float32",
            latency="low", callback=self._callback, **options,
        )
        self._stream.start()
        return self._stream.latency

    def close(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def sing(self, sound):
        with self._lock:
            self._release_all()
            self._voices.append(_Voice(sound))

    def release(self):
        with self._lock:
            self._release_all()

    def _release_all(self):
        for voice in self._voices:
            if voice.fade_left is None:
                voice.fade_left = self.FADE
                voice.tail_position = 0

    # ---- audio

    def _callback(self, out, frames, time_info, status):
        out[:] = self.mix(frames)[:, None]

    def mix(self, frames):
        block = np.zeros(frames, dtype=np.float32)
        with self._lock:
            for voice in self._voices:
                self._add(voice, block)
            self._voices = [v for v in self._voices if not v.done]
        # Gentle limiter: transparent at normal level, never clips.
        return np.tanh(block * self._gain)

    def _add(self, voice, block):
        sound = voice.sound

        if voice.fade_left != 0:
            count = len(block)
            if voice.fade_left is not None:
                count = min(count, voice.fade_left)

            index = voice.position + np.arange(count)
            over = index >= sound.loop_end
            index[over] = (
                (index[over] - sound.loop_end) % voice.loop_length
                + sound.loop_end - voice.loop_length
            )
            chunk = sound.body[index]
            voice.position += count

            if voice.fade_left is not None:
                left = voice.fade_left - np.arange(count)
                chunk = chunk * (left / self.FADE)
                voice.fade_left -= count

            block[:count] += chunk

        if voice.tail_position is not None:
            # The tail fades in while the held vowel fades out.
            chunk = sound.tail[
                voice.tail_position:voice.tail_position + len(block)
            ]
            ramp = np.clip(
                (voice.tail_position + np.arange(len(chunk))) / self.FADE, 0, 1
            )
            block[:len(chunk)] += chunk * ramp
            voice.tail_position += len(chunk)

            if voice.fade_left == 0 and voice.tail_position >= len(sound.tail):
                voice.done = True
