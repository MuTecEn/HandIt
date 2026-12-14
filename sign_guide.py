"""The hand signs as a column of pictures, for people who don't know them yet.

The pictures are signs/C.png ... signs/B.png. Replace a file to show another
drawing or a photo; any size works.
"""

from pathlib import Path

import cv2
import numpy as np

# Highest note first, as in the usual charts
SIGNS = {
    "B": "Ti", "A": "La", "G": "So", "F": "Fa", "E": "Mi", "D": "Re", "C": "Do",
}

PAPER = (255, 255, 255)
INK = (40, 40, 40)
LINE = (215, 215, 215)
NEXT = (140, 235, 255)          # BGR, as the next note in the score
HAND = (40, 140, 0)


class SignGuide:

    def __init__(self, folder, width, font, mirrored=False):
        """mirrored=True shows the signs as made with the left hand."""
        self.width = width
        self.font = font
        self._pictures = {}
        for letter in SIGNS:
            path = Path(folder) / f"{letter}.png"
            # imdecode, because imread fails on paths with special characters
            picture = cv2.imdecode(
                np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE
            )
            if picture is None:
                raise ValueError(f"Can't read {path}")
            self._pictures[letter] = cv2.flip(picture, 1) if mirrored else picture
        self._column = None

    def _build(self, height):
        """Draw the column once for this height."""
        column = np.full((height, self.width, 3), 255, np.uint8)
        edges = np.linspace(0, height, len(SIGNS) + 1).astype(int)
        self._rows = {}

        for letter, top, bottom in zip(SIGNS, edges, edges[1:]):
            self._rows[letter] = (int(top), int(bottom))
            cv2.line(column, (0, top), (self.width, top), LINE, 1)

            middle = (top + bottom) // 2
            cv2.putText(
                column, letter, (10, middle + 2), INK, self.font, 24, 700
            )
            cv2.putText(
                column, SIGNS[letter], (10, middle + 22), INK, self.font, 15, 400
            )

            # All hands at the same scale, so that they can be compared
            space = (self.width - 46, bottom - top - 10)
            scale = min(
                min(space[0] / p.shape[1], space[1] / p.shape[0])
                for p in self._pictures.values()
            )
            hand = cv2.resize(
                self._pictures[letter], None, fx=scale, fy=scale,
                interpolation=cv2.INTER_AREA,
            )
            h, w = hand.shape
            x = 40 + (space[0] - w) // 2
            y = middle - h // 2
            column[y:y + h, x:x + w] = hand[:, :, None]

        cv2.line(column, (0, 0), (0, height), LINE, 1)
        self._column = column

    def draw(self, height, expected, sign):
        """The column; the next sign is yellow, the recognised one is framed."""
        if self._column is None or self._column.shape[0] != height:
            self._build(height)

        column = self._column.copy()

        if expected in self._rows:
            top, bottom = self._rows[expected]
            row = column[top + 1:bottom, 1:]
            row[:] = (row * (np.array(NEXT) / 255)).astype(np.uint8)

        if sign in self._rows:
            top, bottom = self._rows[sign]
            cv2.rectangle(
                column, (3, top + 3), (self.width - 4, bottom - 3), HAND, 3
            )

        return column
