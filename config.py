from pathlib import Path


ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

DATASET_PATH = DATA_DIR / "landmarks.csv"
MODEL_PATH = MODEL_DIR / "gesture_model.joblib"

HAND_MODEL_PATH = ROOT / "hand_landmarker.task"


# ------------------------------------------------------------
# CAMERA
# ------------------------------------------------------------

CAMERA_ID = 0


# ------------------------------------------------------------
# MUSICAL SIGNS
# ------------------------------------------------------------

# These are the labels our first model will learn.
#
# IMPORTANT:
# These are only example labels.
#
# When you collect data, you decide what physical hand sign
# represents C, D, E, etc.

NOTE_TO_MIDI = {
    "C": 60,
    "D": 62,
    "E": 64,
    "F": 65,
    "G": 67,
    "A": 69,
    "B": 71,
}

LABELS = list(NOTE_TO_MIDI.keys())


# ------------------------------------------------------------
# DATA COLLECTION
# ------------------------------------------------------------

SAMPLES_PER_LABEL = 250

# Minimum time between saved samples.
COLLECTION_DELAY = 0.04


# ------------------------------------------------------------
# RECOGNITION
# ------------------------------------------------------------

PREDICTION_CONFIDENCE = 0.75

STABLE_SECONDS = 0.15

REPEAT_SECONDS = 0.35

NOTE_DURATION = 0.18

MIDI_VELOCITY = 100


# ------------------------------------------------------------
# SINGING FROM A SCORE (sing_score.py)
# ------------------------------------------------------------

SCORE_PATH = ROOT / "scores" / "twinkle.musicxml"

# eSpeak NG voice: language + variant. The language must match the lyrics.
#   en-us, en-gb, nb (Norwegian), de, it, la (Latin), el (Greek), ...
#   +f1 ... +f5 = female, +m1 ... +m8 = male
VOICE = "en-us+f3"

# Respell words the voice pronounces badly, per language.
# (On its own, eSpeak reads the word "a" as the letter A.)
PRONUNCIATION = {
    "en": {"a": "uh"},
}

# Sung on notes of a score that has no lyrics.
DEFAULT_SYLLABLE = "la"

VOICE_GAIN = 2.0

# The voice stops when the hand has left the sign for this long. Within this
# time you can move to the next sign without a break in the sound.
RELEASE_SECONDS = 0.35

# Repeated notes (C C): make the sign again. Either leave the sign for at
# least REPEAT_GAP_SECONDS, or beat the hand down by BOUNCE_SIZE (in hand
# lengths) while holding the sign.
REPEAT_GAP_SECONDS = 0.12
BOUNCE_SIZE = 0.35

# The written score in the window. S switches between the score and the letters.
SCORE_VIEW_WIDTH = 1070     # pixels; make it smaller if the window doesn't fit
SCORE_VIEW_HEIGHT = 360     # 360 shows two to three lines of music
SCORE_VIEW_SCALE = 60       # size of the music
CAMERA_HEIGHT = 300         # height of the camera picture above the score

# Pictures of the hand signs at the side of the window. H hides or shows them.
SIGN_PICTURES = ROOT / "signs"
SIGN_GUIDE_WIDTH = 130      # pixels, added to the width of the window
