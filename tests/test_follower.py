"""The score follower without a camera: one simulated frame every 1/30 s."""

from types import SimpleNamespace

from follower import ScoreFollower

FPS = 30


def notes(*steps):
    return [SimpleNamespace(step=s, name=s) for s in steps]


def play(follower, frames, start=0.0):
    """frames: list of (sign, wrist_y, seconds). Returns the actions and the end time."""
    actions, now = [], start
    for sign, wrist, seconds in frames:
        for _ in range(int(round(seconds * FPS))):
            result = follower.update(sign, wrist, now)
            if result:
                actions.append((result[0], result[1].step))
            now += 1 / FPS
    return actions, now


def test_a_held_sign_sings_the_next_note_once():
    f = ScoreFollower(notes("C", "D"))
    actions, _ = play(f, [("C", 1.0, 1.0)])
    assert actions == [("sing", "C")]
    assert f.status == "singing"


def test_a_sign_shorter_than_the_stability_time_does_nothing():
    f = ScoreFollower(notes("C"), stable_seconds=0.15)
    actions, _ = play(f, [("C", 1.0, 0.1), (None, None, 0.5)])
    assert actions == []


def test_a_wrong_sign_waits_and_is_marked():
    f = ScoreFollower(notes("C", "D"))
    actions, _ = play(f, [("E", 1.0, 0.5)])
    assert actions == []
    assert f.status == "wrong"


def test_moving_to_the_next_sign_joins_the_notes():
    f = ScoreFollower(notes("C", "D"))
    actions, _ = play(f, [("C", 1.0, 0.5), ("D", 1.0, 0.5)])
    assert actions == [("sing", "C"), ("sing", "D")]


def test_leaving_the_sign_releases_the_note():
    f = ScoreFollower(notes("C", "D"), release_seconds=0.35)
    actions, _ = play(f, [("C", 1.0, 0.5), (None, None, 0.6)])
    assert actions == [("sing", "C"), ("release", "C")]


def test_a_single_dropped_frame_does_not_release_or_restart():
    f = ScoreFollower(notes("C", "D"))
    actions, now = play(f, [("C", 1.0, 0.5)])
    more, _ = play(f, [(None, None, 1 / FPS), ("C", 1.0, 0.5)], start=now)
    assert actions + more == [("sing", "C")]


def test_a_repeated_note_needs_a_new_gesture():
    f = ScoreFollower(notes("C", "C"), gap_seconds=0.12)
    actions, _ = play(f, [("C", 1.0, 1.0)])
    assert actions == [("sing", "C")]
    assert f.status == "repeat"


def test_leaving_the_sign_briefly_repeats_the_note():
    f = ScoreFollower(notes("C", "C"), gap_seconds=0.12)
    actions, _ = play(f, [("C", 1.0, 0.5), (None, None, 0.2), ("C", 1.0, 0.5)])
    assert actions == [("sing", "C"), ("sing", "C")]


def test_a_downward_beat_while_holding_repeats_the_note():
    f = ScoreFollower(notes("C", "C"), bounce_size=0.35)
    actions, _ = play(f, [("C", 1.0, 0.5), ("C", 1.5, 0.2), ("C", 1.5, 0.3)])
    assert actions == [("sing", "C"), ("sing", "C")]


def test_the_end_of_the_score_is_reported():
    f = ScoreFollower(notes("C"))
    play(f, [("C", 1.0, 0.5), ("E", 1.0, 0.5)])
    assert f.expected is None and f.status == "finished"


def test_jump_moves_within_the_score():
    f = ScoreFollower(notes("C", "D", "E"))
    f.jump(2)
    assert f.expected.step == "E"
    f.jump(99)
    assert f.expected is None
