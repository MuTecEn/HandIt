"""Record the hand signs of one person with one hand.

    python collect_data.py --participant P02 --hand left

Samples are added to data/landmarks.csv; earlier recordings are kept. Only hand
landmarks are stored, no pictures. Keep the list of who is P02 somewhere else.
"""

import argparse
import time

import cv2

import dataset
from config import (
    CAMERA_ID,
    COLLECTION_DELAY,
    DATASET_PATH,
    HAND_MODEL_PATH,
    LABELS,
    SAMPLES_PER_LABEL,
    SIGN_GUIDE_WIDTH,
    SIGN_PICTURES,
)
from sign_guide import SignGuide
from utils import (
    create_landmarker,
    draw_landmarks,
    frame_to_mp_image,
    landmarks_to_features,
    put_text,
)

WINDOW = "Collect Musical Signs"


def participant_code(text):
    try:
        return dataset.check_participant(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error))


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--participant", type=participant_code, required=True,
        help="anonymous code: P02, P03 ... (P01 is the first recording)",
    )
    parser.add_argument("--hand", choices=dataset.HANDS, required=True)
    parser.add_argument(
        "--signs", nargs="+", choices=LABELS, default=LABELS, metavar="SIGN",
        help="record only these signs, e.g. --signs F G (default: all)",
    )
    return parser.parse_args()


def next_session(participant, hand):
    if not DATASET_PATH.exists():
        return 1
    data = dataset.load(DATASET_PATH)
    earlier = data[(data.participant == participant) & (data.hand == hand)]
    return 1 if earlier.empty else int(earlier.session.max()) + 1


def record_sign(camera, landmarker, guide, label, title):
    """Returns the samples of one sign, or None if Q was pressed."""
    samples = []
    collecting = False
    last_save = 0.0

    while True:
        success, frame = camera.read()
        if not success:
            # Keep the window alive and Q working
            if cv2.waitKey(10) & 0xFF == ord("q"):
                return None
            continue

        frame = cv2.flip(frame, 1)
        result = landmarker.detect(frame_to_mp_image(frame))
        hand = result.hand_landmarks[0] if result.hand_landmarks else None
        finished = len(samples) >= SAMPLES_PER_LABEL

        now = time.perf_counter()
        if (
            collecting and not finished and hand is not None
            and now - last_save >= COLLECTION_DELAY
        ):
            samples.append(landmarks_to_features(hand))
            last_save = now

        if hand is not None:
            draw_landmarks(frame, hand)

        if finished:
            status = "DONE"
            keys = "SPACE=save, next sign   R=again   Q=quit"
        else:
            status = "COLLECTING" if collecting else "READY"
            keys = "SPACE=start/pause   R=again   Q=quit"
            if hand is None:
                status += " - no hand visible"

        put_text(frame, f"Sign: {label}   ({title})", 35)
        put_text(frame, f"Status: {status}", 70)
        put_text(frame, f"Samples: {len(samples)}/{SAMPLES_PER_LABEL}", 105)
        put_text(frame, keys, 140, 0.6)

        if guide is not None:
            frame = cv2.hconcat([frame, guide.draw(frame.shape[0], label, None)])
        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return None
        if key == ord("r"):
            samples, collecting = [], False
        if key == ord(" "):
            if finished:
                return samples
            collecting = not collecting


def main():
    arguments = parse_arguments()

    if not HAND_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {HAND_MODEL_PATH}. Download the MediaPipe Hand "
            f"Landmarker model and put it in the project folder."
        )

    session = next_session(arguments.participant, arguments.hand)
    title = f"{arguments.participant}, {arguments.hand} hand, session {session}"

    try:
        guide = SignGuide(
            SIGN_PICTURES, SIGN_GUIDE_WIDTH, cv2.FontFace("sans"),
            mirrored=arguments.hand == "left",
        )
    except (OSError, ValueError) as error:
        print(f"No pictures of the hand signs: {error}")
        guide = None

    print(f"Recording {title}.")
    print("For every sign: make it, press SPACE, and keep it while moving the")
    print("hand a little (nearer, further, turned slightly). SPACE saves it.")

    landmarker = create_landmarker(HAND_MODEL_PATH)
    camera = cv2.VideoCapture(CAMERA_ID)

    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open webcam.")

        for label in arguments.signs:
            samples = record_sign(camera, landmarker, guide, label, title)
            if samples is None:
                print("Stopped. Signs saved before this one are kept.")
                break

            # One sign at a time, so that a half-recorded sign is never stored
            dataset.append(
                DATASET_PATH, label, arguments.participant, arguments.hand,
                session, samples,
            )
            print(f"Saved {label}: {len(samples)} samples")
        else:
            print("All signs recorded. Run train.py to use them.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
