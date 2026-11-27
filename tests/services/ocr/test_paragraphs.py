"""Unit tests for the paragraph algorithm: pure functions, no model needed.

The coordinates follow the real sample tests/paddle/data/1.jpg: the line height is about 60,
an indented first line starts at an x_min of about 180 and every other line at about 55.
"""

import pytest

from cool_english.services.ocr.paragraphs import (
    ExtractResult,
    TextBlock,
    extract_paragraphs,
    join_text,
    make_block,
)


def block(
    text: str, x_min: float, y_min: float, x_max: float, y_max: float, score: float = 1.0
) -> TextBlock:
    """Build a TextBlock from a rectangle [x_min, y_min, x_max, y_max]."""
    return make_block(text, score, [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]])


def line(
    text: str, x_min: float = 55, y_min: float = 0, y_max: float = 60, score: float = 1.0
) -> TextBlock:
    """Build a TextBlock that spans a whole line."""
    return block(text, x_min, y_min, 1100, y_max, score)


@pytest.mark.parametrize(
    ("prev", "curr", "expected"),
    [
        ("Hello", "world", "Hello world"),
        ("amazing.", "Yaming", "amazing. Yaming"),
        ("Pine,", "the", "Pine, the"),
        ('said."', "He", 'said." He'),
        ("Hello", ", world", "Hello, world"),
        # CJK text is joined without a space
        ("\u4f60\u597d", "\u4e16\u754c", "\u4f60\u597d\u4e16\u754c"),
        # ASCII punctuation followed by CJK text: no space either
        ("family.", "\u6211\u4eec", "family.\u6211\u4eec"),
        ("", "a", "a"),
        ("a", "", "a"),
    ],
)
def test_join_text(prev: str, curr: str, expected: str) -> None:
    assert join_text(prev, curr) == expected


def test_make_block_takes_bounding_box_of_quadrilateral() -> None:
    b = make_block("  hi  ", 0.9, [[10, 5], [40, 8], [38, 30], [8, 28]])
    assert b.text == "hi"
    assert b.score == 0.9
    assert (b.x_min, b.y_min, b.x_max, b.y_max) == (8, 5, 40, 30)
    assert b.y_center == 17.5
    assert b.height == 25


def test_make_block_height_is_at_least_one() -> None:
    assert make_block("x", 1.0, [[0, 0], [5, 0], [5, 0], [0, 0]]).height == 1.0


def test_indent_starts_new_paragraph() -> None:
    result = extract_paragraphs(
        [
            line("Yaming went to Mount Huangshan with", x_min=180, y_min=38, y_max=99),
            line("his family.", y_min=122, y_max=181),
            line("Emma went back to the US with her", x_min=180, y_min=533, y_max=589),
            line("mum and sister.", y_min=618, y_max=669),
        ]
    )
    assert result.paragraphs == [
        "Yaming went to Mount Huangshan with his family.",
        "Emma went back to the US with her mum and sister.",
    ]
    assert result.full_text == (
        "Yaming went to Mount Huangshan with his family."
        "\n\n"
        "Emma went back to the US with her mum and sister."
    )
    assert result.raw_count == 4
    assert len(result.lines) == 4


def test_sentence_end_inside_paragraph_keeps_space() -> None:
    result = extract_paragraphs(
        [
            line("The landscape there was amazing."),
            line("Yaming saw the Guest-Greeting Pine,", y_min=85, y_max=145),
            line("the Sea of Clouds, lots of strange rocks, and", y_min=170, y_max=230),
        ]
    )
    assert result.paragraphs == [
        "The landscape there was amazing. Yaming saw the Guest-Greeting Pine, "
        "the Sea of Clouds, lots of strange rocks, and"
    ]


def test_large_vertical_gap_starts_new_paragraph() -> None:
    result = extract_paragraphs(
        [line("First paragraph."), line("Second paragraph.", y_min=200, y_max=260)]
    )
    assert result.paragraphs == ["First paragraph.", "Second paragraph."]


def test_lines_are_ordered_top_to_bottom_regardless_of_input_order() -> None:
    result = extract_paragraphs(
        [line("Second paragraph.", y_min=200, y_max=260), line("First paragraph.")]
    )
    assert result.paragraphs == ["First paragraph.", "Second paragraph."]


def test_blocks_on_same_row_are_joined_left_to_right() -> None:
    result = extract_paragraphs(
        [
            block("world", 100, 0, 300, 60),
            block("Hello", 0, 2, 90, 58),  # given out of order on purpose
            block("!", 300, 0, 320, 60),
        ]
    )
    assert result.paragraphs == ["Hello world!"]
    assert result.raw_count == 3
    assert len(result.lines) == 1
    assert (result.lines[0].x_min, result.lines[0].x_max) == (0, 320)
    assert (result.lines[0].y_min, result.lines[0].y_max) == (0, 60)


def test_low_confidence_blocks_are_dropped() -> None:
    result = extract_paragraphs(
        [line("Keep this."), line("Drop this.", y_min=200, y_max=260, score=0.3)],
        min_confidence=0.5,
    )
    assert result.paragraphs == ["Keep this."]
    assert result.raw_count == 1


def test_blank_blocks_are_dropped() -> None:
    result = extract_paragraphs([line("Keep this."), line("   ", y_min=200, y_max=260)])
    assert result.paragraphs == ["Keep this."]
    assert result.raw_count == 1


def test_no_blocks() -> None:
    assert extract_paragraphs([]) == ExtractResult(
        paragraphs=[], full_text="", raw_count=0, lines=[]
    )
