"""Test the sign recogniser on people it hasn't seen, then train the final one.

    python train.py                 test, then save a model trained on everything
    python train.py --test-only     test, keep the current model

Every recording is used twice: as it is, and mirrored, so that the recogniser
works with either hand. Tests always use recordings as they are.
"""

import argparse
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import dataset
from config import DATASET_PATH, MODEL_DIR, MODEL_PATH, PREDICTION_CONFIDENCE

PREVIOUS_MODEL_PATH = MODEL_DIR / "gesture_model_previous.joblib"
RESULTS_PATH = MODEL_DIR / "evaluation.csv"
BLOCKS = 5


def train_model(data):
    features = data[dataset.FEATURES].to_numpy()
    labels = data.label.to_numpy()

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    return model.fit(
        np.vstack([features, dataset.mirror(features)]),
        np.concatenate([labels, labels]),
    )


def predict(model, data):
    """The recordings with two new columns: right sign, and confident enough."""
    probabilities = model.predict_proba(data[dataset.FEATURES].to_numpy())
    return data[dataset.INFO].assign(
        predicted=model.classes_[probabilities.argmax(axis=1)],
        accepted=probabilities.max(axis=1) >= PREDICTION_CONFIDENCE,
    )


def by_person(data):
    """Train on all people except one, test on that one."""
    return pd.concat(
        predict(
            train_model(data[data.participant != person]),
            data[data.participant == person],
        )
        for person in data.participant.unique()
    )


def by_block(data):
    """Leave out one uninterrupted part of every recording at a time.

    Neighbouring frames are nearly identical, so a random split would put copies
    of the training data in the test.
    """
    groups = data.groupby(dataset.INFO)
    size = groups.label.transform("size")
    block = groups.cumcount() * BLOCKS // size
    return pd.concat(
        predict(train_model(data[block != b]), data[block == b])
        for b in range(BLOCKS)
    )


def summary(results, columns):
    """Percentages for every group, and the sign that went wrong most often."""
    rows = []
    for key, group in results.groupby(columns):
        right = group.predicted == group.label
        wrong = group.assign(right=right).groupby("label").right.mean()
        rows.append({
            **dict(zip(columns, key)),
            "frames": len(group),
            "accuracy": 100 * right.mean(),
            "accepted_correct": 100 * (right & group.accepted).mean(),
            "accepted_wrong": 100 * (~right & group.accepted).mean(),
            "weakest_sign": f"{wrong.idxmin()} {100 * wrong.min():.0f}%",
        })
    return pd.DataFrame(rows).round(1)


def evaluate(data):
    people = data.participant.nunique()

    if people > 1:
        test = "new person"
        results = by_person(data)
        print(f"\nTest on people the recogniser has not seen ({people} people):")
    else:
        test = "same person"
        results = by_block(data)
        print("\nOnly one person has been recorded, so this shows how well the")
        print("recogniser knows that person. It says nothing about others:")

    table = summary(results, ["participant", "hand"])
    print(table.to_string(index=False))

    if len(table) > 1:
        values = ["accuracy", "accepted_correct", "accepted_wrong"]
        print("\nMean of the rows above:")
        print(table[values].mean().round(1).to_string())
        print("\nLowest accepted_correct:", table.accepted_correct.min())

    table.insert(0, "test", test)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved to {RESULTS_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--test-only", action="store_true", help="don't replace the model"
    )
    arguments = parser.parse_args()

    data = dataset.load(DATASET_PATH)
    print(f"{len(data)} samples from {data.participant.nunique()} participant(s)")
    print(
        data.groupby(["participant", "hand", "session"]).size()
        .rename("samples").reset_index().to_string(index=False)
    )

    evaluate(data)

    if arguments.test_only:
        return

    print("\nTraining the final model on all recordings ...")
    model = train_model(data)

    if MODEL_PATH.exists():
        shutil.copyfile(MODEL_PATH, PREVIOUS_MODEL_PATH)
        print(f"The previous model is kept as {PREVIOUS_MODEL_PATH.name}")
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
