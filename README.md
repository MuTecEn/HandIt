# Singing with your hands

Sing a song by making hand signs in front of a webcam. The program follows a musical score.
When you make the sign for the next note, a synthetic voice sings the syllable written under
that note, at the right pitch, for as long as you hold the sign.

There are seven signs, one for each letter: C D E F G A B. They are the Curwen hand signs used
in music teaching (do re mi fa so la ti), with do always on C. One hand is enough, and it can be
either hand.

## Quick start

You need a webcam, speakers or headphones, and [uv](https://docs.astral.sh/uv/). 

Open a terminal in this folder and run:

```
uv sync
uv run python sing_score.py
```

The same commands work on Windows, macOS and Linux, with Python 3.10 or newer. The first line
installs everything and is only needed once. The second starts "Twinkle,
Twinkle, Little Star". A trained recogniser is included, so you don't have to train anything
first. It has only learned one person's hand so far, so it may not recognise yours well until
you [record your own signs](#record-your-own-signs).

## Sing a song

```
uv run python sing_score.py scores/aloha_oe.mxl
```

Wait until the terminal says `Ready. Make the first sign.` The voice is prepared first, which
takes a few seconds for a short song and 20 seconds or more for a long one.

1. Make the sign marked **yellow** in the column on the right. The voice starts after you have
   held it for a moment.
2. Hold the sign for as long as the note should last.
3. Move to the next sign. If you are quick, the notes are joined without a gap.
4. If the same note comes twice, make the sign again, or move your hand down in a short beat
   while holding it.

Nothing happens if you make a wrong sign: the song waits for the right one. In the score, green
is the note being sung and yellow the next one. The next note turns red while you hold a wrong
sign.

| Key | Action |
|---|---|
| `Q` | Quit |
| `R` | Start again from the beginning |
| `B` / `N` | Go one note back / skip one note |
| `S` | Switch between the written score and letters only |
| `H` | Hide or show the pictures of the hand signs |

### Options

| Option | Meaning | Example |
|---|---|---|
| `--voice` | Language and type of voice. The language must match the words. | `--voice de+f3` |
| `--verse` | Which line of words to sing | `--verse 2` |
| `--part` | Which part of the score to sing, counted from 0. Normally the first part with words is used. | `--part 1` |
| `--hand` | Draws the sign pictures for the left or right hand. Both are always recognised. | `--hand left` |

Voices: `en-us`, `en-gb`, `nb` (Norwegian), `de`, `el` (Greek) and many more, followed by
`+f1` to `+f5` for female or `+m1` to `+m8` for male.

### Use your own songs

Any MusicXML file (`.musicxml`, `.xml` or `.mxl`) with one sung melody works. You can export one
from MuseScore. A score without words is sung on "la". [scores/README.md](scores/README.md) lists
the songs, their sources and the options they need.

## Record your own signs

```
uv run python collect_data.py --participant P02 --hand left
```

- **Participant:** use a code, never a name. P01 is taken. One person keeps the same code for
  both hands and for later recordings. Keep the list of names and codes outside this folder.
- **Hand:** `left` or `right`. This has to be correct, because the results are reported per hand.

For each sign: make it, press `SPACE`, and hold it while moving your hand a little (nearer,
further away, slightly turned). After 250 samples, press `SPACE` again to save it and go on.

| Key | Action |
|---|---|
| `SPACE` | Start or pause; when a sign is finished, save it |
| `R` | Record this sign again |
| `Q` | Quit. Finished signs are kept, the current one is not. |

To record only some signs, add for example `--signs F G`.

Only the positions of 21 points on the hand are stored, no pictures. Recordings are added to
`data/landmarks.csv`; nothing is overwritten.

## Train the recogniser

```
uv run python train.py
```

This takes a few seconds and does two things:

1. **Tests** how well signs are recognised (see below).
2. **Trains** a new recogniser on all recordings and saves it as `models/gesture_model.joblib`.
   `sing_score.py` and `app.py` use it the next time they start.

The recogniser it replaces is kept as `models/gesture_model_previous.joblib`. Only one is kept,
so copy that file elsewhere if you want to keep it for longer. To go back, copy it over
`gesture_model.joblib`.

## Test

### The recogniser

```
uv run python train.py --test-only
```

This tests without replacing the recogniser.

- **Two or more people recorded:** it trains on everyone except one person, tests on that
  person, and repeats this for each of them. This shows how well it works for someone new.
- **One person recorded:** it leaves out one part of the recording at a time. This only shows
  how well it knows that person.

| Column | Meaning |
|---|---|
| `accuracy` | Percentage of video frames where the best guess was right |
| `accepted_correct` | Right **and** confident enough to be used. This matters most when singing. |
| `accepted_wrong` | Wrong but still used. This should be close to 0. |
| `weakest_sign` | The sign with the lowest accuracy |

The result is also saved in `models/evaluation.csv`. At present, with one person (P01, right
hand), accuracy is 97.1%, accepted and correct 89.2%, and accepted and wrong 0.0%.

### A score, without camera or sound

This prints the bar, pitch and syllable of every note, so you can check a new song before
singing it:

```
uv run python -c "from score import load_score; [print(n.bar, n.name, n.syllable) for n in load_score('scores/twinkle.musicxml')]"
```

### Everything together

Run `sing_score.py` and sing a short song. `Your hand:` shows the recognised sign and the
confidence, from 0 to 1. Below 0.75, no sign is shown.

### Automatic tests

```
uv run pytest
```

This tests the score follower (`follower.py`) with simulated hand signs, without a camera or
sound: when a note starts and ends, wrong signs, repeated notes and the downward beat. Voice and
display have been tested with simulated input; a documented test with real performers or
listeners is still missing.

## If something goes wrong

| Problem | What to try |
|---|---|
| `Could not open webcam` | Close other programs that use the camera, or change `CAMERA_ID` in `config.py` to 1 |
| `Your hand: ---` all the time | Show the whole hand, improve the light, and hold it at the same angle as in the pictures. If that doesn't help, record your own signs and train. |
| The words sound wrong | Choose the voice for the language of the song with `--voice` |
| Every note is sung on "la" | The score has no words, or they are on another line: try `--verse 2` |
| A single word is mispronounced | Add a respelling under `PRONUNCIATION` in `config.py` |
| The window doesn't fit on the screen | Make `SCORE_VIEW_WIDTH` smaller in `config.py` |
| `'Anna' is not a participant code` | Use P and a number, such as P02 |

## What each file does

**Programs you run**

| File | What it does |
|---|---|
| `sing_score.py` | Main program: follows a score and sings it |
| `collect_data.py` | Records the hand signs of one person |
| `train.py` | Tests the recogniser and trains a new one |
| `app.py` | The first version: each sign plays one fixed MIDI note, without a score or words |

**Parts they use**

| File | What it does |
|---|---|
| `config.py` | All settings: camera, confidence, timing, voice, window size |
| `score.py` | Reads a score and turns it into a list of notes with syllables |
| `follower.py` | Decides when the next note starts and when it ends |
| `singer.py` | Makes the singing voice and plays it |
| `score_view.py` | Draws the score and marks the current note |
| `sign_guide.py` | Draws the column with the hand signs |
| `dataset.py` | Reads and writes the recordings, and mirrors them for the other hand |
| `utils.py` | Finds the hand in a camera picture and turns it into numbers for the recogniser |

**Data and models**

| File or folder | What it contains |
|---|---|
| `data/landmarks.csv` | All recorded signs (kept locally, not in the repository) |
| `data/landmarks_original.csv` | Backup of the first recording in its old format (local) |
| `models/` | The recogniser, the previous one, and the latest test results |
| `hand_landmarker.task` | Google's MediaPipe model that finds the hand |
| `scores/` | Songs |
| `signs/` | Pictures of the seven hand signs. Their origin and licence are unknown, so don't publish them. |

**Documentation and project files**

| File or folder | What it contains |
|---|---|
| `TECHNICAL_LOG.md` | How it works in detail, why it was built this way, test results, open questions (local) |
| `paper/` | Draft of the paper for NIME 2027, with planning notes (local) |
| `CLAUDE.md` | Instructions for the AI assistant used in this project (local) |
| `pyproject.toml`, `uv.lock` | The Python packages the project needs |
| `tests/` | Automatic tests of the score follower |
| `requirements.txt`, `src/` | Not used |

## How it works

```
Before:   score ──> notes and syllables ──> sound for every note
Live:     webcam ──> 21 points on the hand ──> sign ──> is it the next note? ──> sing
```

1. MediaPipe finds 21 points on the hand in every video frame.
2. A random forest, trained with `train.py`, decides which sign they form.
3. The follower compares the sign with the next note in the score.
4. If they match, the prepared sound is played until the hand moves on. The voice is made with
   eSpeak NG (speech) and WORLD (pitch and length).

Everything runs on your own computer, without an internet connection.
