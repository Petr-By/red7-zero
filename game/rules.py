"""Win condition evaluators for Red7."""

from functools import lru_cache
from typing import List
from .cards import Card, Color

# Import colors for convenient use
RED    = Color.RED
ORANGE = Color.ORANGE
YELLOW = Color.YELLOW
GREEN  = Color.GREEN
BLUE   = Color.BLUE
INDIGO = Color.INDIGO
VIOLET = Color.VIOLET


def qualifying_cards(palette: List[Card], rule: Color) -> List[Card]:
    """
    Return the qualifying subset of palette under rule.

    Returns an empty list if no cards qualify (e.g. no even cards for GREEN).
    A player with 0 qualifying cards is never winning.
    """
    if not palette:
        return []

    if rule == RED:
        return [max(palette)]

    elif rule == ORANGE:
        from collections import Counter
        counts = Counter(c.number for c in palette)
        max_cnt = max(counts.values())
        # Tie on count: higher number wins
        best_num = max(n for n, cnt in counts.items() if cnt == max_cnt)
        return [c for c in palette if c.number == best_num]

    elif rule == YELLOW:
        from collections import Counter
        counts = Counter(c.color for c in palette)
        max_cnt = max(counts.values())
        tied_colors = [col for col, cnt in counts.items() if cnt == max_cnt]
        # Tie: color with highest individual card
        best_color = max(
            tied_colors,
            key=lambda col: max(c for c in palette if c.color == col),
        )
        return [c for c in palette if c.color == best_color]

    elif rule == GREEN:
        return [c for c in palette if c.is_even()]  # may be empty

    elif rule == BLUE:
        # One card per color: highest of each represented color
        seen: dict = {}
        for c in palette:
            if c.color not in seen or c > seen[c.color]:
                seen[c.color] = c
        return list(seen.values())

    elif rule == INDIGO:
        return _best_run(palette)

    elif rule == VIOLET:
        return [c for c in palette if c.is_below_4()]  # may be empty

    raise ValueError(f"Unknown rule color: {rule}")


def _best_run(palette: List[Card]) -> List[Card]:
    """
    Return cards forming the best consecutive run (for INDIGO rule).

    Longest run wins; ties broken by highest card in the run.
    Returns at most one card per number (highest card of each number in run).
    If no multi-card run exists, returns [highest single card].
    """
    if not palette:
        return []

    # Collect highest card per number
    best_of_num: dict = {}
    for c in palette:
        if c.number not in best_of_num or c > best_of_num[c.number]:
            best_of_num[c.number] = c

    numbers = sorted(best_of_num.keys())

    # Find all consecutive runs
    runs: List[List[int]] = []
    cur = [numbers[0]]
    for n in numbers[1:]:
        if n == cur[-1] + 1:
            cur.append(n)
        else:
            runs.append(cur)
            cur = [n]
    runs.append(cur)

    # Best run: longest; ties → run with highest card
    best = max(runs, key=lambda r: (len(r), best_of_num[r[-1]]))
    return [best_of_num[n] for n in best]


def _summary_uncached(keys: tuple, rule: int):
    """(number of qualifying cards, key of the highest qualifying card) for a palette given as card keys
    (key = number * 8 + color, so key order == Card order). Same rules as qualifying_cards(), without building lists."""
    if not keys:
        return 0, -1
    if rule == 6:                                    # RED: highest card
        return 1, max(keys)
    if rule == 5:                                    # ORANGE: most cards of one number; tie -> higher number
        cnt = {}
        for k in keys:
            n = k >> 3
            cnt[n] = cnt.get(n, 0) + 1
        mc = max(cnt.values())
        bn = max(n for n, c in cnt.items() if c == mc)
        return mc, max(k for k in keys if k >> 3 == bn)
    if rule == 4:                                    # YELLOW: most cards of one color; tie -> color of the highest card
        cnt, top = {}, {}
        for k in keys:
            c = k & 7
            cnt[c] = cnt.get(c, 0) + 1
            if k > top.get(c, -1):
                top[c] = k
        mc = max(cnt.values())
        return mc, max(top[c] for c, n in cnt.items() if n == mc)
    if rule == 3:                                    # GREEN: even cards
        q = [k for k in keys if not (k >> 3) & 1]
    elif rule == 0:                                  # VIOLET: below 4
        q = [k for k in keys if (k >> 3) < 4]
    elif rule == 2:                                  # BLUE: highest card of each color
        top = {}
        for k in keys:
            c = k & 7
            if k > top.get(c, -1):
                top[c] = k
        return len(top), max(top.values())
    elif rule == 1:                                  # INDIGO: longest run of consecutive numbers; tie -> higher top card
        best = {}
        for k in keys:
            n = k >> 3
            if k > best.get(n, -1):
                best[n] = k
        nums = sorted(best)
        run_start, best_len, best_top = nums[0], 0, -1
        prev = nums[0]
        for i, n in enumerate(nums):
            if i and n != prev + 1:
                run_start = n
            prev = n
            ln = n - run_start + 1
            top = best[n]
            if ln > best_len or (ln == best_len and top > best_top):
                best_len, best_top = ln, top
        return best_len, best_top
    else:
        raise ValueError(f"Unknown rule color: {rule}")
    return (len(q), max(q)) if q else (0, -1)


_summary = lru_cache(maxsize=1 << 18)(_summary_uncached)


def card_keys(palette: List[Card]) -> tuple:
    return tuple([c.number * 8 + c.color for c in palette])


def is_winning(my_palette: List[Card], opp_palette: List[Card], rule: Color) -> bool:
    """
    Return True if my_palette strictly beats opp_palette under rule.

    Tie-breaking: count first, then highest qualifying card.
    A player with 0 qualifying cards is never winning.
    """
    r = int(rule)
    n1, m1 = _summary(card_keys(my_palette), r)
    if n1 == 0:
        return False
    n2, m2 = _summary(card_keys(opp_palette), r)
    return n1 > n2 or (n1 == n2 and m1 > m2)


def is_winning_reference(my_palette: List[Card], opp_palette: List[Card], rule: Color) -> bool:
    """Original list-building implementation, kept as the oracle for tests."""
    my_q  = qualifying_cards(my_palette,  rule)
    opp_q = qualifying_cards(opp_palette, rule)

    if len(my_q) == 0:
        return False
    if len(my_q) > len(opp_q):
        return True
    if len(my_q) < len(opp_q):
        return False
    return max(my_q) > max(opp_q)


def count_qualifying(palette: List[Card], rule: Color) -> int:
    """Convenience wrapper: number of qualifying cards."""
    return len(qualifying_cards(palette, rule))
