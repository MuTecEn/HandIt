import time
import cv2
import joblib
import mido

from config import (
    CAMERA_ID,
    HAND_MODEL_PATH,
    LABELS,
    MIDI_VELOCITY,
    MODEL_PATH,
    NOTE_DURATION,
    NOTE_TO_MIDI,
    PREDICTION_CONFIDENCE,
    REPEAT_SECONDS,
    STABLE_SECONDS,
)

from utils import (
    create_landmarker,
    draw_landmarks,
    frame_to_mp_image,
    landmarks_to_features,
    put_text,
)


def open_midi():
    outputs = mido.get_output_names()

    print()
    print("MIDI outputs:")

    for i, name in enumerate(outputs):
        print(f"[{i}] {name}")

    if not outputs:
        print()
        print("No MIDI device found.")
        print("Recognition will still work.")
        return None

    # Use the first MIDI output
    output = mido.open_output(outputs[0])

    print()
    print(f"Using MIDI output:")
    print(outputs[0])

    return output


def set_instrument(midi_out, program=52):
    """
    Select a General MIDI instrument.

    General MIDI programs:
        0  = Acoustic Grand Piano
        52 = Choir Aahs
        53 = Voice Oohs
        54 = Synth Voice
        40 = Violin
        41 = Viola
        42 = Cello
        73 = Flute
        66 = Alto Sax
        71 = Clarinet
    """

    if midi_out is None:
        return

    midi_out.send(
        mido.Message(
            "program_change",
            program=program,
            channel=0,
        )
    )

    print(f"MIDI instrument changed to program {program}")


def play_note(midi_out, note):
    if midi_out is None:
        print(f"PLAY NOTE: {note}")
        return

    # Note ON
    midi_out.send(
        mido.Message(
            "note_on",
            note=int(note),
            velocity=MIDI_VELOCITY,
            channel=0,
        )
    )

    # Hold note
    time.sleep(NOTE_DURATION)

    # Note OFF
    midi_out.send(
        mido.Message(
            "note_off",
            note=int(note),
            velocity=0,
            channel=0,
        )
    )


def main():

    # Check MediaPipe model
    if not HAND_MODEL_PATH.exists():
        raise FileNotFoundError(
            "MediaPipe model not found."
        )

    # Check trained gesture model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found.\n"
            "Run train.py first."
        )

    # Load trained classifier
    model = joblib.load(MODEL_PATH)

    # Create MediaPipe hand detector
    landmarker = create_landmarker(HAND_MODEL_PATH)

    # Open MIDI
    midi_out = open_midi()

    # -----------------------------------------
    # CHANGE MIDI INSTRUMENT HERE
    # -----------------------------------------

    # 52 = Choir Aahs
    set_instrument(midi_out, 52)

    # -----------------------------------------

    # Open webcam
    camera = cv2.VideoCapture(CAMERA_ID)

    if not camera.isOpened():
        raise RuntimeError(
            "Could not open webcam."
        )

    current_prediction = None
    prediction_since = None
    last_played = 0

    print()
    print("============================")
    print(" SIGN LANGUAGE MUSIC PLAYER")
    print("============================")
    print()
    print("Instrument: Choir Aahs")
    print()
    print("Show a trained sign.")
    print("Press Q to quit.")
    print()

    try:

        while True:

            success, frame = camera.read()

            if not success:
                continue

            # Mirror webcam
            frame = cv2.flip(frame, 1)

            # Detect hand
            result = landmarker.detect(
                frame_to_mp_image(frame)
            )

            prediction = None
            confidence = 0.0

            # -----------------------------------------
            # HAND DETECTED
            # -----------------------------------------

            if result.hand_landmarks:

                hand = result.hand_landmarks[0]

                # Draw landmarks
                draw_landmarks(
                    frame,
                    hand
                )

                # Convert landmarks to model features
                features = landmarks_to_features(
                    hand
                ).reshape(1, -1)

                # Get probabilities
                probabilities = model.predict_proba(
                    features
                )[0]

                # Best prediction
                best = probabilities.argmax()

                prediction = model.classes_[best]

                confidence = float(
                    probabilities[best]
                )

                # Reject uncertain predictions
                if confidence < PREDICTION_CONFIDENCE:
                    prediction = None

            # -----------------------------------------
            # STABILITY CHECK
            # -----------------------------------------

            now = time.time()

            if prediction != current_prediction:

                current_prediction = prediction

                if prediction is not None:
                    prediction_since = now
                else:
                    prediction_since = None

            stable = (
                prediction is not None
                and prediction_since is not None
                and now - prediction_since >= STABLE_SECONDS
            )

            # Don't repeatedly play the same sign
            can_play = (
                now - last_played >= REPEAT_SECONDS
            )

            # -----------------------------------------
            # PLAY NOTE
            # -----------------------------------------

            if stable and can_play:

                midi_note = NOTE_TO_MIDI.get(
                    prediction
                )

                if midi_note is not None:

                    print(
                        f"{prediction} | "
                        f"confidence={confidence:.2f} | "
                        f"MIDI={midi_note}"
                    )

                    play_note(
                        midi_out,
                        midi_note
                    )

                    last_played = time.time()

            # -----------------------------------------
            # DISPLAY
            # -----------------------------------------

            if prediction:

                text = (
                    f"Note: {prediction}  "
                    f"confidence: {confidence:.2f}"
                )

            else:

                text = "Note: ---"

            put_text(
                frame,
                text,
                40,
                0.8
            )

            put_text(
                frame,
                "C D E F G A B",
                80
            )

            put_text(
                frame,
                "Instrument: Choir Aahs",
                120
            )

            put_text(
                frame,
                "Q = quit",
                160
            )

            # Show camera
            cv2.imshow(
                "Sign Language Music",
                frame
            )

            # Quit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()

        cv2.destroyAllWindows()

        landmarker.close()

        if midi_out:
            midi_out.close()


if __name__ == "__main__":
    main()