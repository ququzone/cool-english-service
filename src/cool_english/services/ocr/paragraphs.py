"""Turn OCR text blocks into paragraphs.

Pure functions with no dependency on PaddleOCR, in three steps:
1. group blocks into lines by vertical position (group_lines);
2. sort each line horizontally and join it (merge_line);
3. split lines into paragraphs on large vertical gaps or indented lines (split_paragraphs).
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# Same line: the vertical distance is below this fraction of the average line height.
LINE_Y_TOLERANCE = 0.55
# New paragraph: the vertical gap exceeds this fraction of the average line height.
PARAGRAPH_GAP_RATIO = 0.85
# New paragraph: the line starts further right than the previous line by more than this
# fraction of the average line height.
PARAGRAPH_INDENT_RATIO = 1.5

_ALNUM = re.compile(r"[A-Za-z0-9]")
# ASCII sentence or word punctuation, optionally followed by quotes or closing brackets,
# as in `amazing.`, `Pine,` or `said."`.
_TRAILING_PUNCT = re.compile(r"""[.,!?;:]["')\]]*$""")
_LEADING_WORD = re.compile(r"""[A-Za-z0-9"'(\[]""")


@dataclass(frozen=True)
class TextBlock:
    """One OCR text block: the text of a single detected box and its bounding rectangle."""

    text: str
    score: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    y_center: float
    height: float


@dataclass(frozen=True)
class TextLine:
    """One line of text: several blocks joined together, with their bounding rectangle."""

    text: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    height: float


@dataclass(frozen=True)
class ExtractResult:
    """Paragraphs extracted from one page."""

    paragraphs: list[str]
    full_text: str
    raw_count: int
    lines: list[TextLine]


def make_block(text: str, score: float, poly: Iterable[Iterable[float]]) -> TextBlock:
    """Build a TextBlock from a quadrilateral [[x1, y1], [x2, y2], [x3, y3], [x4, y4]].

    Only the bounding rectangle of the quadrilateral is kept.
    """
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return TextBlock(
        text=text.strip(),
        score=score,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        y_center=(y_min + y_max) / 2.0,
        height=max(y_max - y_min, 1.0),
    )


def join_text(prev: str, curr: str) -> str:
    """Join two pieces of text, adding a space where one is needed.

    - Letters or digits on both sides: English words need a space between them.
    - `prev` ends with ASCII punctuation and `curr` starts with a letter or digit:
      `amazing.` + `Yaming` becomes `amazing. Yaming`.
    - Anything else (including CJK text) is concatenated directly.
    """
    if not prev:
        return curr
    if not curr:
        return prev

    both_words = bool(_ALNUM.match(prev[-1]) and _ALNUM.match(curr[0]))
    punct_then_word = bool(_TRAILING_PUNCT.search(prev) and _LEADING_WORD.match(curr[0]))
    return f"{prev} {curr}" if both_words or punct_then_word else f"{prev}{curr}"


def group_lines(blocks: Iterable[TextBlock]) -> list[list[TextBlock]]:
    """Group blocks into lines by vertical position; the lines run roughly top to bottom."""
    lines: list[list[TextBlock]] = []
    for block in sorted(blocks, key=lambda b: b.y_center):
        for line in lines:
            avg_y = sum(b.y_center for b in line) / len(line)
            avg_h = sum(b.height for b in line) / len(line)
            if abs(block.y_center - avg_y) < avg_h * LINE_Y_TOLERANCE:
                line.append(block)
                break
        else:
            lines.append([block])
    return lines


def merge_line(blocks: Sequence[TextBlock]) -> TextLine:
    """Join the blocks of one line into a single TextLine, left to right."""
    ordered = sorted(blocks, key=lambda b: b.x_min)
    text = ""
    for block in ordered:
        text = join_text(text, block.text)
    return TextLine(
        text=text,
        x_min=min(b.x_min for b in ordered),
        x_max=max(b.x_max for b in ordered),
        y_min=min(b.y_min for b in ordered),
        y_max=max(b.y_max for b in ordered),
        height=sum(b.height for b in ordered) / len(ordered),
    )


def split_paragraphs(lines: Sequence[TextLine]) -> list[str]:
    """Start a new paragraph on a large vertical gap or a clearly indented line.

    `lines` must be sorted top to bottom.
    """
    if not lines:
        return []

    paragraphs: list[str] = []
    current = lines[0].text
    prev = lines[0]
    for curr in lines[1:]:
        vertical_gap = curr.y_min - prev.y_max
        avg_height = (prev.height + curr.height) / 2.0

        is_large_gap = vertical_gap > avg_height * PARAGRAPH_GAP_RATIO
        is_indented = (curr.x_min - prev.x_min) > avg_height * PARAGRAPH_INDENT_RATIO

        if is_large_gap or is_indented:
            paragraphs.append(current)
            current = curr.text
        else:
            current = join_text(current, curr.text)
        prev = curr

    if current:
        paragraphs.append(current)
    return paragraphs


def extract_paragraphs(blocks: Iterable[TextBlock], min_confidence: float = 0.5) -> ExtractResult:
    """Turn the text blocks of one page into paragraphs.

    Blocks whose score is below `min_confidence` are dropped.
    """
    items = [b for b in blocks if b.score >= min_confidence and b.text]
    lines = sorted((merge_line(line) for line in group_lines(items)), key=lambda line: line.y_min)
    paragraphs = split_paragraphs(lines)
    return ExtractResult(
        paragraphs=paragraphs,
        full_text="\n\n".join(paragraphs),
        raw_count=len(items),
        lines=lines,
    )
