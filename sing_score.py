"""Sing a score with hand signs.

Every sign moves one note forward in the score, and the voice sings the
syllable written under that note, on the pitch written in the score.

    python sing_score.py scores/twinkle.musicxml
"""

import argparse
import time

import cv2
import joblib
import numpy as np

from config import (
    BOUNCE_SIZE,
    CAMERA_HEIGHT,
    CAMERA_ID,
    DEFAULT_SYLLABLE,
    HAND_MODEL_PATH,
    MODEL_PATH,
    PREDICTION_CONFIDENCE,
    PRONUNCIATION,
    RELEASE_SECONDS,
    REPEAT_GAP_SECONDS,
    SCORE_PATH,
    SCORE_VIEW_HEIGHT,
    SCORE_VIEW_SCALE,
    SCORE_VIEW_WIDTH,
    SIGN_GUIDE_WIDTH,
    SIGN_PICTURES,
    STABLE_SECONDS,
    VOICE,
    VOICE_GAIN,
)
from follower import ScoreFollower
from score import load_score
from score_view import ScoreView
from sign_guide import SignGuide
from singer import Mixer, Singer
from utils import (
    create_landmarker,
    draw_landmarks,
    frame_to_mp_image,
    landmarks_to_features,
)

WINDOW = "Sing the score"

WHITE = (255, 255, 255)
GREY = (150, 150, 150)
GREEN = (120, 230, 120)
YELLOW = (80, 220, 255)
RED = (90, 90, 255)


# ------------------------------------------------------------- recognition

def load_classifier():
    model = joblib.load(MODEL_PATH)
    # For one hand at a time, a single thread is about 5x faster.
    model.n_jobs = 1
    return model


def classify(model, features):
    """Returns (sign or None, confidence)."""
    probabilities = model.predict_proba(features.reshape(1, -1))[0]
    best = probabilities.argmax()
    confidence = float(probabilities[best])

    if confidence < PREDICTION_CONFIDENCE:
        return None, confidence
    return str(model.classes_[best]), confidence


def wrist_height(hand, frame):
    """Wrist position measured in hand sizes, so distance doesn't matter."""
    height, width = frame.shape[:2]
    points = np.array([[p.x * width, p.y * height] for p in hand])
    size = np.linalg.norm(points - points[0], axis=1).max()
    return points[0, 1] / max(size, 1.0)


# ------------------------------------------------------------------- voice

def render_all(singer, notes):
    """Prepare the sound of every note before the performance."""
    sounds = []
    sung = None                 # the note whose syllable is being sung

    for i, note in enumerate(notes):
        if not note.melisma:
            sung = note
        continues = i + 1 < len(notes) and notes[i + 1].melisma
        sounds.append(singer.render(note, sung, continues))

    return sounds


# ----------------------------------------------------------------- display

class Display:

    def __init__(self):
        # Unlike the built-in Hershey fonts, this one has ø, å, é, θ ...
        self.font = cv2.FontFace("sans")
        self._canvas = None

    def text(self, frame, text, x, y, color=WHITE, size=20, weight=400):
        cv2.putText(frame, text, (x, y), color, self.font, size, weight)

    def headline(self, follower):
        """What to do next, and its colour."""
        expected = follower.expected

        if expected is None:
            return "End of the score - R to start again", GREEN
        if follower.status == "repeat":
            return f"Again: {expected.step}   (beat or re-make the sign)", YELLOW

        where = f"bar {expected.bar}, beat {expected.beat:.3g}"
        return (
            f"Next: {expected.step}   ({expected.name}, {where})",
            RED if follower.status == "wrong" else WHITE,
        )

    def letters(self, frame, follower, x, y, width):
        """The notes around the current position as letters with syllables.

        The last sung note is on the left; y is the bottom of the strip.
        """
        slot = 80
        first = max(0, follower.position - 2)
        previous_bar = None

        for i, note in enumerate(
            follower.notes[first:first + (width - 20) // slot]
        ):
            left = x + 20 + i * slot
            index = first + i

            if index < follower.position:
                color = GREEN if note is follower.sounding else GREY
            elif index == follower.position:
                color = YELLOW
            else:
                color = WHITE

            if note.bar != previous_bar:
                cv2.line(frame, (left - 8, y - 105), (left - 8, y - 15), GREY, 1)
                self.text(frame, note.bar, left - 4, y - 92, GREY, 13)
                previous_bar = note.bar

            self.text(frame, note.step, left, y - 55, color, 30, 700)
            self.text(frame, note.syllable or "~", left, y - 25, color, 18)

    def draw(
        self, frame, follower, sign, confidence, score_view=None, guide=None
    ):
        """Returns the picture for the window."""
        if score_view is None:
            picture = self._camera_view(frame, follower, sign, confidence)
        else:
            picture = self._score_view(
                frame, follower, sign, confidence, score_view
            )
        if guide is None:
            return picture

        expected = follower.expected.step if follower.expected else None
        return cv2.hconcat(
            [picture, guide.draw(picture.shape[0], expected, sign)]
        )

    def _status(self, canvas, follower, sign, confidence, x):
        headline, color = self.headline(follower)
        self.text(canvas, headline, x, 36, color, 24, 600)

        seen = f"{sign}  {confidence:.2f}" if sign else "---"
        self.text(canvas, f"Your hand: {seen}", x, 64, GREY, 18)
        self.text(
            canvas, "Q quit   R restart   B back   N skip   "
            "S score/letters   H hand signs",
            x, 88, GREY, 14,
        )

    def _syllable(self, canvas, follower, x, y):
        if follower.sounding is not None:
            self.text(
                canvas, follower.sounding.syllable or "~", x, y, GREEN, 48, 700
            )

    def _camera_view(self, frame, follower, sign, confidence):
        """The camera over the whole window, with the notes as letters."""
        height, width = frame.shape[:2]

        # Dark bands, so the text is readable on any background
        frame[:100] = frame[:100] // 3
        frame[height - 120:] = frame[height - 120:] // 3

        self._status(frame, follower, sign, confidence, 20)
        self._syllable(frame, follower, 20, height - 145)
        self.letters(frame, follower, 0, height, width)
        return frame

    def _score_view(self, frame, follower, sign, confidence, score_view):
        """The camera and the letters on top, the written score below."""
        height, width = frame.shape[:2]
        camera_width = min(
            round(width * CAMERA_HEIGHT / height), score_view.width // 2
        )
        camera = cv2.resize(
            frame, (camera_width, CAMERA_HEIGHT), interpolation=cv2.INTER_LINEAR
        )

        # Reused for every frame: making a new picture takes longer
        if self._canvas is None:
            self._canvas = np.empty(
                (CAMERA_HEIGHT + score_view.height, score_view.width, 3), np.uint8
            )
        top = self._canvas[:CAMERA_HEIGHT]
        cv2.rectangle(top, (0, 0), top.shape[1::-1], (34, 34, 34), -1)
        top[:, :camera_width] = camera

        self._status(top, follower, sign, confidence, camera_width + 20)
        self._syllable(top, follower, camera_width + 20, 160)
        self.letters(
            top, follower, camera_width, CAMERA_HEIGHT,
            score_view.width - camera_width,
        )
        self._canvas[CAMERA_HEIGHT:] = score_view.draw(follower)
        return self._canvas


# -------------------------------------------------------------------- main

def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "score", nargs="?", default=SCORE_PATH,
        help="MusicXML file (.musicxml, .xml, .mxl)",
    )
    parser.add_argument(
        "--part", type=int, default=None,
        help="part number, from 0 (default: first part with lyrics)",
    )
    parser.add_argument(
        "--verse", type=int, default=1, help="which line of lyrics to sing"
    )
    parser.add_argument(
        "--voice", default=VOICE, help="eSpeak NG voice, e.g. nb+f3"
    )
    parser.add_argument(
        "--hand", choices=("right", "left"), default="right",
        help="how the sign pictures are drawn; both hands are recognised",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()

    for path in (HAND_MODEL_PATH, MODEL_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")

    print(f"Reading {arguments.score}")
    notes = load_score(
        arguments.score, arguments.part, arguments.verse, DEFAULT_SYLLABLE
    )
    print(f"{len(notes)} notes. Preparing the voice ({arguments.voice}) ...")

    singer = Singer(arguments.voice, PRONUNCIATION, DEFAULT_SYLLABLE)
    sounds = render_all(singer, notes)

    follower = ScoreFollower(
        notes,
        stable_seconds=STABLE_SECONDS,
        gap_seconds=REPEAT_GAP_SECONDS,
        release_seconds=RELEASE_SECONDS,
        bounce_size=BOUNCE_SIZE,
    )

    model = load_classifier()
    landmarker = create_landmarker(HAND_MODEL_PATH)
    display = Display()

    try:
        score_view = ScoreView(
            arguments.score, notes,
            SCORE_VIEW_WIDTH, SCORE_VIEW_HEIGHT, SCORE_VIEW_SCALE,
        )
    except Exception as error:      # singing works without the picture
        print(f"The score can't be drawn, showing letters instead: {error}")
        score_view = None
    show_score = score_view is not None

    try:
        guide = SignGuide(
            SIGN_PICTURES, SIGN_GUIDE_WIDTH, display.font,
            mirrored=arguments.hand == "left",
        )
    except (OSError, ValueError) as error:
        print(f"No pictures of the hand signs: {error}")
        guide = None
    show_guide = guide is not None

    mixer = Mixer(VOICE_GAIN)
    camera = cv2.VideoCapture(CAMERA_ID)

    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open webcam.")

        latency = mixer.open()
        print(f"Audio latency: {latency * 1000:.0f} ms")
        print("Ready. Make the first sign.")

        while True:
            success, frame = camera.read()
            if not success:
                # Keep the window alive and Q working
                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break
                continue

            now = time.perf_counter()
            frame = cv2.flip(frame, 1)
            result = landmarker.detect(frame_to_mp_image(frame))

            sign, confidence, wrist = None, 0.0, None

            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                sign, confidence = classify(model, landmarks_to_features(hand))
                wrist = wrist_height(hand, frame)
                draw_landmarks(frame, hand)

            event = follower.update(sign, wrist, now)

            if event is not None:
                action, note = event
                if action == "sing":
                    mixer.sing(sounds[note.index])
                    print(
                        f"bar {note.bar} beat {note.beat:g} | "
                        f"{note.name} | {note.syllable or '~'}"
                    )
                else:
                    mixer.release()

            cv2.imshow(WINDOW, display.draw(
                frame, follower, sign, confidence,
                score_view if show_score else None,
                guide if show_guide else None,
            ))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                show_score = not show_score and score_view is not None
            if key == ord("h"):
                show_guide = not show_guide and guide is not None
            if key in (ord("r"), ord("b"), ord("n")):
                mixer.release()
                follower.jump({
                    ord("r"): 0,
                    ord("b"): follower.position - 1,
                    ord("n"): follower.position + 1,
                }[key])

    finally:
        mixer.close()
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
