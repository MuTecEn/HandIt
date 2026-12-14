"""The recorded hand signs: file format, mirroring and anonymous codes.

Every row of data/landmarks.csv is one video frame:

    label        the sign (C D E F G A B)
    participant  an anonymous code such as P02, never a name
    hand         right or left
    session      1, 2, ... for this participant and hand
    f0 ... f62   21 landmarks x 3 coordinates, see utils.landmarks_to_features
"""

import csv
import re

import pandas as pd

INFO = ["label", "participant", "hand", "session"]
FEATURES = [f"f{i}" for i in range(63)]
HANDS = ("right", "left")


def check_participant(code):
    """Only codes like P02 are accepted, so that no names end up in the data."""
    code = code.strip().upper()
    if not re.fullmatch(r"P\d{2,3}", code):
        raise ValueError(
            f"'{code}' is not a participant code. Use P and a number: P02, P03 ..."
        )
    return code


def load(path):
    if not path.exists():
        raise FileNotFoundError(f"No recordings at {path}. Run collect_data.py first.")

    data = pd.read_csv(path)
    missing = [c for c in INFO + FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"{path} has no column {missing[0]}.")
    return data


def append(path, label, participant, hand, session, samples):
    """Add the samples of one finished sign."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()

    with path.open("a", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(INFO + FEATURES)
        for sample in samples:
            writer.writerow([label, participant, hand, session, *sample.tolist()])


def mirror(features):
    """The same signs made with the other hand: x changes direction."""
    mirrored = features.copy()
    mirrored[:, 0::3] *= -1
    return mirrored
