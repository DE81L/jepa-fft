"""Row A52 slice 2's date phrases (`jepa.mind.when.parse_when`), against a fixed clock.

Standard library and pytest only. The clock is Tuesday 11 March 2025, 08:15, in a zone an hour east of UTC, so a
window read in UTC instead of the clock's own zone is an hour off and seen.

What each test would catch:

* a registered rule read wrong: "a week ago" not 10 to 4 days back, "last week" not Monday to Sunday with a day each
  side, "N units ago" not +/- 30 %, "the other day" not 6 to 1 days, "on Monday" today or tomorrow, "in September" a
  month ahead;
* a phrase read that was not registered, or a count misread ("a couple of", "a few", digits);
* the zone ignored, a naive clock accepted;
* the widening not once or not the window's own length each side.

Run 2026-10-06 in sandbox copies against "a week ago" a day wider, ``% 7 or 7`` as ``% 7``, the year rule's ``<=`` as
``<``, ``_midnight`` on a UTC copy and ``span`` halved: all caught.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind.when import Window, parse_when  # noqa: E402

ZONE = timezone(timedelta(hours=1))
NOW = datetime(2025, 3, 11, 8, 15, tzinfo=ZONE)   # a Tuesday
DAY = timedelta(days=1)


def at(y, m, d, h=0, mi=0) -> datetime:
    return datetime(y, m, d, h, mi, tzinfo=ZONE)


@pytest.mark.parametrize("text, lo, hi", [
    ("do you remember the book I pasted a week ago?", NOW - 10 * DAY, NOW - 4 * DAY),
    ("the one from one week ago", NOW - 10 * DAY, NOW - 4 * DAY),
    ("what about last week's list", at(2025, 3, 2), at(2025, 3, 11)),          # Mon 3 to Sun 9, a day each side
    ("I sent it yesterday", at(2025, 3, 10), at(2025, 3, 11)),
    ("the article from the other day", NOW - 6 * DAY, NOW - DAY),
    ("the notes I gave you on Monday", at(2025, 3, 10), at(2025, 3, 11)),
    ("the notes I gave you last Tuesday", at(2025, 3, 4), at(2025, 3, 5)),     # today is Tuesday: a week back
    ("the doc from Sunday", None, None),                                       # "from Sunday" is not registered
    ("the plan I pasted in March", at(2025, 3, 1), at(2025, 4, 1)),            # this month counts
    ("the plan I pasted in September", at(2024, 9, 1), at(2024, 10, 1)),       # last year's
    ("the plan I pasted in December", at(2024, 12, 1), at(2025, 1, 1)),
    ("3 days ago", NOW - 3 * DAY - 0.3 * 3 * DAY, NOW - 3 * DAY + 0.3 * 3 * DAY),
    ("two weeks ago", NOW - 14 * DAY - 0.3 * 14 * DAY, NOW - 14 * DAY + 0.3 * 14 * DAY),
    ("a couple of days ago", NOW - 2 * DAY - 0.6 * DAY, NOW - 2 * DAY + 0.6 * DAY),
    ("a few weeks ago", NOW - 21 * DAY - 6.3 * DAY, NOW - 21 * DAY + 6.3 * DAY),
    ("a day ago", NOW - 1.3 * DAY, NOW - 0.7 * DAY),
])
def test_each_registered_phrase_reads_as_its_window(text, lo, hi):
    got = parse_when(text, NOW)
    if lo is None:
        assert got is None
        return
    assert (got.lo, got.hi) == (lo, hi), text
    assert got.lo.utcoffset() == ZONE.utcoffset(None) and not got.widened


@pytest.mark.parametrize("text", ["this morning", "last month", "earlier", "a while back", "today", "weekly",
                                  "the week before", "in a week", "months ago", "Mondays are long"])
def test_anything_else_is_no_window(text):
    assert parse_when(text, NOW) is None


@pytest.mark.parametrize("text, lo", [
    # A52's dev, 2026-10-06: a day of the month, read whole; the weekday alone read these a week or more off
    ("what was the article I sent you on Wednesday the 5th called?", at(2025, 3, 5)),     # 5 March is a Wednesday
    ("the book I pasted on Saturday the 1st", at(2025, 3, 1)),
    ("the story I pasted on Tuesday the 11th", at(2025, 3, 11)),                          # today counts
    ("the plan from Thursday the 20th", at(2025, 2, 20)),                                  # 20 March is ahead
    ("the email I pasted on Friday the 31st", at(2025, 1, 31)),                            # no 31 February
    ("the thing I pasted on the 1st", at(2025, 3, 1)),
    ("in the article from the 12th", at(2025, 2, 12)),
    ("as of Wednesday the 19th", at(2025, 2, 19)),               # without "on": the most recent 19th a Wednesday
])
def test_a_day_of_the_month_is_its_whole_day(text, lo):
    got = parse_when(text, NOW)
    assert (got.lo, got.hi) == (lo, lo + DAY), text


def test_a_named_weekday_matches_the_day_within_a_year_and_else_the_latest_day():
    # the 4ths back from today: 4 March and 4 February were Tuesdays, 4 December a Wednesday, 4 November a Monday
    assert parse_when("on Wednesday the 4th", NOW).lo == at(2024, 12, 4)
    assert parse_when("on Monday the 4th", NOW).lo == at(2024, 11, 4)
    # no 31st in the year back was a Monday: the most recent 31st; 31 March 2024, a Sunday, is still in the year
    assert parse_when("on Monday the 31st", NOW).lo == at(2025, 1, 31)
    assert parse_when("on Sunday the 31st", NOW).lo == at(2024, 3, 31)
    # the phrase is the whole day phrase, and a bare weekday is still the weekday rule
    assert parse_when("on Wednesday the 5th", NOW).phrase == "on wednesday the 5th"
    assert parse_when("on Wednesday", NOW).lo == at(2025, 3, 5)
    assert parse_when("the 12th", NOW) is None and parse_when("moved to the 13th", NOW) is None


def test_the_first_phrase_wins_and_case_and_apostrophes_do_not_matter():
    got = parse_when("Yesterday? no, Last Week", NOW)
    assert got.phrase == "yesterday" and (got.lo, got.hi) == (at(2025, 3, 10), at(2025, 3, 11))
    assert parse_when("LAST WEEK", NOW).phrase == "last week"


def test_the_zone_is_the_clocks_own_and_a_naive_clock_is_refused():
    # At 00:30 in the clock's zone it is still the day before in UTC: "yesterday" is read in the clock's zone.
    early = datetime(2025, 3, 11, 0, 30, tzinfo=ZONE)
    got = parse_when("yesterday", early)
    assert (got.lo, got.hi) == (at(2025, 3, 10), at(2025, 3, 11))
    with pytest.raises(ValueError, match="aware"):
        parse_when("yesterday", datetime(2025, 3, 11, 8, 15))


def test_a_window_holds_its_span_and_widens_once_by_its_own_length():
    w = parse_when("yesterday", NOW)
    assert at(2025, 3, 10, 12) in w and at(2025, 3, 10, 12).timestamp() in w
    assert at(2025, 3, 11) not in w and at(2025, 3, 9, 23, 59) not in w
    wide = w.widen()
    assert (wide.lo, wide.hi, wide.widened) == (at(2025, 3, 9), at(2025, 3, 12), True)
    assert wide.record() == {"phrase": "yesterday", "lo": at(2025, 3, 9).isoformat(), "hi": at(2025, 3, 12).isoformat(),
                             "widened": True}
    assert isinstance(wide, Window)
