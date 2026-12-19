"""Card primitives for Red7."""

from enum import IntEnum
from dataclasses import dataclass
from typing import List


class Color(IntEnum):
    """Color ranking: higher value = stronger. Reflects VIOLET=0 ... RED=6."""
    VIOLET = 0
    INDIGO = 1
    BLUE   = 2
    GREEN  = 3
    YELLOW = 4
    ORANGE = 5
    RED    = 6


# Short name → Color mapping for parsing
_SHORT_TO_COLOR = {
    'V': Color.VIOLET,
    'I': Color.INDIGO,
    'B': Color.BLUE,
    'G': Color.GREEN,
    'Y': Color.YELLOW,
    'O': Color.ORANGE,
    'R': Color.RED,
}

_COLOR_TO_SHORT = {v: k for k, v in _SHORT_TO_COLOR.items()}
_COLOR_TO_NAME  = {
    Color.VIOLET: 'Violet',
    Color.INDIGO: 'Indigo',
    Color.BLUE:   'Blue',
    Color.GREEN:  'Green',
    Color.YELLOW: 'Yellow',
    Color.ORANGE: 'Orange',
    Color.RED:    'Red',
}


@dataclass(frozen=True, order=True)
class Card:
    """
    A Red7 card. Comparable: higher number > lower; color breaks ties.

    Sort key is (number, color.value) so natural ordering works correctly:
        Card(7, RED) > Card(7, ORANGE) > Card(6, RED) > ... > Card(1, VIOLET)
    """
    number: int   # 1–7
    color:  Color

    def __post_init__(self):
        if not (1 <= self.number <= 7):
            raise ValueError(f"Card number must be 1–7, got {self.number}")

    def is_even(self) -> bool:
        return self.number % 2 == 0

    def is_below_4(self) -> bool:
        return self.number < 4

    def is_odd(self) -> bool:
        return self.number % 2 == 1

    def short_name(self) -> str:
        """e.g. '7R', '3V', '4G'"""
        return f"{self.number}{_COLOR_TO_SHORT[self.color]}"

    def full_name(self) -> str:
        """e.g. 'Red 7', 'Violet 3'"""
        return f"{_COLOR_TO_NAME[self.color]} {self.number}"

    def __repr__(self) -> str:
        return self.short_name()


def make_deck() -> List[Card]:
    """Return all 49 Red7 cards (unsorted)."""
    return [Card(n, c) for c in Color for n in range(1, 8)]


def card_from_short(s: str) -> Card:
    """Parse short notation like '7R', '3V', '4G' → Card."""
    if len(s) != 2:
        raise ValueError(f"Invalid short card notation: {s!r}")
    number = int(s[0])
    color  = _SHORT_TO_COLOR[s[1].upper()]
    return Card(number, color)
