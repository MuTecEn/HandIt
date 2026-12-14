"""Follows the performer's hand through the score.

Pure logic: it gets one observation per video frame and answers with what the
voice has to do. It knows nothing about cameras or sound.
"""

from collections import deque


class ScoreFollower:

    def __init__(
        self,
        notes,
        stable_seconds=0.15,
        gap_seconds=0.12,
        release_seconds=0.35,
        bounce_size=0.35,
        bounce_window=0.30,
    ):
        self.notes = notes
        self.stable_seconds = stable_seconds
        self.gap_seconds = gap_seconds
        self.release_seconds = release_seconds
        self.bounce_size = bounce_size
        self.bounce_window = bounce_window
        self.jump(0)

    # ---------------------------------------------------------- position

    @property
    def expected(self):
        """The next note to sign, or None at the end of the score."""
        if self.position < len(self.notes):
            return self.notes[self.position]
        return None

    def jump(self, position):
        """Move to a position in the score (restart, skip, go back)."""
        self.position = max(0, min(position, len(self.notes)))
        self.sounding = None        # note being sung now
        self.held_sign = None       # sign that was used for the last note
        self.armed = True           # False = a repeated note needs a new gesture
        self.status = "ready"       # ready / singing / wrong / repeat / finished
        self._sign = None
        self._sign_since = None
        self._dropout = False       # True = no sign in the previous frame
        self._away_since = None
        self._wrist = deque()
        self._settled = True        # False = still finishing the last beat

    # ------------------------------------------------------------ update

    def update(self, sign, wrist_y, now):
        """Feed one frame.

        sign     recognised note letter, or None
        wrist_y  height of the wrist in hand sizes (grows downwards), or None
        now      time in seconds

        Returns ("sing", note), ("release", note) or None.
        """
        # The recogniser now and then loses the hand for a single frame. Don't
        # let that restart the stability timer.
        dropout = sign is None and not self._dropout
        self._dropout = sign is None

        if sign != self._sign and not dropout:
            self._sign = sign
            self._sign_since = now

        stable = (
            sign is not None
            and now - self._sign_since >= self.stable_seconds
        )

        # How long has the hand been away from the sign it last sang?
        if self.held_sign is None or sign == self.held_sign:
            self._away_since = None
        elif self._away_since is None:
            self._away_since = now

        away = 0.0 if self._away_since is None else now - self._away_since

        # A repeated note (C C) needs the sign to be made again: either leave
        # the sign for a moment, or beat the hand downwards while holding it.
        bounced = self._bounce(wrist_y, now)

        if not self.armed and (away >= self.gap_seconds or bounced):
            self.armed = True

        expected = self.expected

        if expected is not None and stable and self.armed and sign == expected.step:
            return self._sing(expected)

        self._update_status(sign, stable)

        if self.sounding is not None and away >= self.release_seconds:
            note, self.sounding = self.sounding, None
            return ("release", note)

        return None

    # --------------------------------------------------------- internals

    def _sing(self, note):
        self.position += 1
        self.sounding = note
        self.held_sign = note.step
        self._away_since = None
        self._settled = False
        self.status = "singing"

        following = self.expected
        self.armed = following is None or following.step != note.step
        return ("sing", note)

    def _update_status(self, sign, stable):
        if self.expected is None:
            self.status = "finished"
        elif not self.armed:
            self.status = "repeat"
        elif stable and sign != self.expected.step and not (
            self.sounding is not None and sign == self.held_sign
        ):
            self.status = "wrong"
        elif self.sounding is not None:
            self.status = "singing"
        else:
            self.status = "ready"

    def _bounce(self, wrist_y, now):
        if wrist_y is None:
            self._wrist.clear()
            return False

        # One downward beat counts once, however large: ignore the rest of the
        # stroke until the hand stops moving down.
        if not self._settled:
            self._settled = not self._wrist or wrist_y <= self._wrist[-1][1]
            self._wrist.clear()

        self._wrist.append((now, wrist_y))
        while now - self._wrist[0][0] > self.bounce_window:
            self._wrist.popleft()

        highest = min(y for _, y in self._wrist)
        return wrist_y - highest >= self.bounce_size
