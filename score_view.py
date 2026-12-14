"""Draws the written score and marks the current position in it.

Verovio engraves the part that is being sung. Every note gets an id in the
MusicXML first, so its place in the picture is known exactly. The picture is
made once, at startup; during the performance it is only cropped and coloured.
"""

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import resvg_py
import verovio

SVG = "{http://www.w3.org/2000/svg}"

# Music symbols inside text (tempo, chord names) use a font that is not
# installed on the system. Replace them by ordinary Unicode characters.
TEXT_SYMBOLS = {
    0xECA2: "𝅝", 0xECA3: "𝅗𝅥", 0xECA5: "♩", 0xECA7: "♪", 0xECB7: ".",
    0xE260: "♭", 0xE261: "♮", 0xE262: "♯",
    0xED60: "♭", 0xED61: "♮", 0xED62: "♯",
    0xEA64: "♭", 0xEA65: "♮", 0xEA66: "♯",
}

# BGR. The bands are multiplied with the paper, so black stays black.
SUNG = ((190, 240, 190), (40, 140, 0))          # band, notehead
NEXT = ((140, 235, 255), (0, 110, 230))
WRONG = ((200, 200, 255), (40, 40, 220))


# --------------------------------------------------------------- MusicXML

def _read_xml(path):
    """The MusicXML text of a .musicxml, .xml or compressed .mxl file."""
    path = Path(path)
    if not zipfile.is_zipfile(path):
        return path.read_bytes()

    with zipfile.ZipFile(path) as archive:
        container = ET.fromstring(archive.read("META-INF/container.xml"))
        for element in container.iter():
            if element.tag.endswith("rootfile"):
                return archive.read(element.get("full-path"))
    raise ValueError(f"No score inside {path}")


def _find_part(root, index):
    """music21 counts every staff of a piano part as a part of its own."""
    for part in root.findall("part"):
        staves = [int(s.text) for s in part.iter("staves")]
        index -= max(staves, default=1)
        if index < 0:
            return part
    raise ValueError("The part is not in the score.")


def _tag_notes(part):
    """Give every note an id.

    Returns {(measure, onset in quarters, step, octave): [ids]}. Notes tied to
    the first one are included, because they are sung as one note.
    """
    found = {}
    tied = {}               # pitch: ids of the tied note that is still going on
    divisions = 1.0
    count = 0

    for number, measure in enumerate(part.findall("measure")):
        time = onset = 0.0

        for element in measure:
            if element.tag == "attributes":
                divisions = float(element.findtext("divisions", divisions))
                continue

            length = float(element.findtext("duration", 0)) / divisions

            if element.tag == "backup":
                time -= length
            elif element.tag == "forward":
                time += length
            elif element.tag == "note":
                if element.find("chord") is None:
                    onset = time
                    time += length

                pitch = element.find("pitch")
                if pitch is None or element.find("grace") is not None:
                    continue

                count += 1
                name = f"note-{count}"
                element.set("id", name)
                step, octave = pitch.findtext("step"), pitch.findtext("octave")
                height = (step, pitch.findtext("alter"), octave)
                ties = {t.get("type") for t in element.findall("tie")}

                key = (number, round(onset, 3), step, int(octave))
                if "stop" in ties and height in tied:
                    ids = tied[height]
                    ids.append(name)
                    # In chords, a tied note may still be sung on its own
                    found.setdefault(key, [name])
                else:
                    ids = [name]
                    found.setdefault(key, ids)

                if "start" in ties:
                    tied[height] = ids
                else:
                    tied.pop(height, None)

    return found


def _prepare(path, notes):
    """The score with only the sung part and verses, and the ids per note."""
    root = ET.fromstring(_read_xml(path))
    if root.tag != "score-partwise":
        raise ValueError(f"Can't draw a {root.tag} file.")

    part = _find_part(root, notes[0].source[0])
    places = _tag_notes(part)

    for other in root.findall("part"):
        if other is not part:
            root.remove(other)

    part_list = root.find("part-list")
    for entry in list(part_list):
        if entry.get("id") != part.get("id"):
            part_list.remove(entry)
            continue
        for tag in ("part-name", "part-abbreviation"):
            for name in entry.findall(tag):
                name.text = ""
        for tag in ("part-name-display", "part-abbreviation-display"):
            for name in entry.findall(tag):
                entry.remove(name)

    # With many verses there would be no room for the music. Number the sung
    # ones from 1, because Verovio leaves empty lines for missing numbers.
    sung = sorted({n.verse for n in notes if n.verse})
    lines = {str(verse): str(i) for i, verse in enumerate(sung, 1)}
    for note in part.iter("note"):
        for lyric in note.findall("lyric"):
            number = lyric.get("number")
            if not sung or number is None:
                continue
            if number in lines:
                lyric.set("number", lines[number])
            else:
                note.remove(lyric)

    ids = [
        places.get((n.source[1], n.source[2], n.step, n.source[3]), [])
        for n in notes
    ]
    return ET.tostring(root, encoding="unicode"), ids


# --------------------------------------------------------------- engraving

def _flatten_text(text):
    """Rewrite Verovio's nested text as plain runs the renderer understands."""
    runs = []

    def collect(element, style):
        style = {
            **style,
            **{
                k: v for k, v in element.attrib.items()
                if k.startswith("font-") or (k in "xy" and element is not text)
            },
        }
        if element.text and element.text.strip("\n\r\t ") != "":
            runs.append((element.text, dict(style)))
            # A new position holds for the first run only
            for key in "xy":
                style.pop(key, None)
        for child in element:
            if child.tag == SVG + "tspan":
                collect(child, style)
            if child.tail and child.tail.strip("\n\r\t "):
                runs.append((child.tail, dict(style)))

    collect(text, {})

    for child in list(text):
        text.remove(child)
    text.text = None

    for content, style in runs:
        content = "".join(
            TEXT_SYMBOLS.get(ord(c), "" if 0xE000 <= ord(c) <= 0xF8FF else c)
            for c in content
        )
        if style.get("font-family") in ("Leipzig", "Bravura"):
            style["font-family"] = "Segoe UI Symbol"
            if set(content) <= set("♭♮♯"):
                style["font-size"] = "405px"        # as the letters around it
        ET.SubElement(text, SVG + "tspan", style).text = content


def _engrave(xml, width, scale):
    """Returns the picture, {id: box} and the systems.

    A system is (top, bottom, highest text), in pixels.
    """
    toolkit = verovio.toolkit()
    toolkit.setOptions({
        "pageWidth": round(width * 100 / scale),
        "pageHeight": 60000,
        "scale": scale,
        "adjustPageHeight": True,
        "breaks": "auto",
        "header": "none",
        "footer": "none",
        "svgBoundingBoxes": True,
    })
    if not toolkit.loadData(xml):
        raise ValueError("Verovio can't read the score.")

    pictures, boxes, systems = [], {}, []
    top = 0

    for page in range(1, toolkit.getPageCount() + 1):
        root = ET.fromstring(toolkit.renderToSVG(page))
        for text in root.iter(SVG + "text"):
            _flatten_text(text)

        png = resvg_py.svg_to_bytes(
            svg_string=ET.tostring(root, encoding="unicode"),
            background="white", width=width, serif_family="Times New Roman",
        )
        picture = cv2.imdecode(
            np.frombuffer(bytes(png), np.uint8), cv2.IMREAD_COLOR
        )

        # From Verovio's drawing units to pixels
        drawing = next(
            e for e in root.iter(SVG + "svg") if e.get("class") == "definition-scale"
        )
        unit = picture.shape[1] / float(drawing.get("viewBox").split()[2])
        margin = next(
            e for e in drawing.iter(SVG + "g") if e.get("class") == "page-margin"
        )
        left, above = map(
            float, re.findall(r"-?[\d.]+", margin.get("transform"))[:2]
        )

        for system in drawing.iter(SVG + "g"):
            if system.get("class") != "system":
                continue

            extent, texts = [], []
            for group in system.iter(SVG + "g"):
                box = group.find(SVG + "rect")
                name = group.get("id", "")
                if box is None or not name.startswith("bbox-"):
                    continue
                x = (float(box.get("x")) + left) * unit
                y = (float(box.get("y")) + above) * unit + top
                w = float(box.get("width")) * unit
                h = float(box.get("height")) * unit

                if name.startswith("bbox-note-"):
                    boxes[name[5:]] = (x, y, w, h)
                if group.get("class").split()[0] in ("staff", "note"):
                    extent += [y, y + h]

            for text in system.iter(SVG + "text"):
                if text.get("y"):
                    texts.append((float(text.get("y")) + above) * unit + top)

            if extent:
                systems.append((
                    min(extent),
                    max(extent + [y + 6 for y in texts]),
                    min(extent + [y - 24 for y in texts]),
                ))

        pictures.append(picture)
        top += picture.shape[0]

    return np.vstack(pictures), boxes, systems


# ----------------------------------------------------------------- display

class ScoreView:
    """A window on the engraved score that follows the performer."""

    def __init__(self, path, notes, width, height, scale=60):
        xml, ids = _prepare(path, notes)
        self.picture, boxes, self.systems = _engrave(xml, width, scale)
        self.boxes = [[boxes[i] for i in group if i in boxes] for group in ids]
        self.width, self.height = width, height

        if not any(self.boxes):
            raise ValueError("The notes were not found in the drawing.")

        # White below the last system, so that it can be scrolled to the top
        missing = height - self.picture.shape[0]
        if missing > 0:
            self.picture = cv2.copyMakeBorder(
                self.picture, 0, missing, 0, 0,
                cv2.BORDER_CONSTANT, value=(255, 255, 255),
            )
        self._scroll = None

    def _system(self, box):
        middle = box[1] + box[3] / 2
        return min(
            self.systems,
            key=lambda s: max(s[0] - middle, middle - s[1], 0),
        )

    def _mark(self, crop, offset, index, colors):
        band, ink = colors

        for x, y, w, h in self.boxes[index]:
            top, bottom, _ = self._system((x, y, w, h))
            left, right = int(x - 7), int(x + w + 7)
            rows = slice(max(0, int(top - offset) - 6), max(0, int(bottom - offset) + 4))
            area = crop[rows, max(0, left):right]
            area[:] = (area * (np.array(band) / 255)).astype(np.uint8)

            head = crop[
                max(0, int(y - offset)):max(0, int(y + h - offset) + 1),
                max(0, int(x)):int(x + w) + 1,
            ]
            head[head.max(axis=2) < 110] = ink

    def draw(self, follower):
        """The part of the score around the current position."""
        last = len(self.boxes) - 1
        boxes = self.boxes[min(follower.position, last)]

        if boxes:
            target = self._system(boxes[0])[2] - 8
            target = min(max(target, 0), self.picture.shape[0] - self.height)
            if self._scroll is None:
                self._scroll = target
            # Glide to the next line instead of jumping
            self._scroll += (target - self._scroll) * 0.25
            if abs(target - self._scroll) < 1:
                self._scroll = target

        offset = int(self._scroll or 0)
        crop = self.picture[offset:offset + self.height].copy()

        if follower.position <= last:
            wrong = follower.status == "wrong"
            self._mark(crop, offset, follower.position, WRONG if wrong else NEXT)
        if follower.sounding is not None:
            self._mark(crop, offset, follower.sounding.index, SUNG)

        return crop
