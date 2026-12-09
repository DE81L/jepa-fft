"""Row A52 slice 2: a date phrase in a turn read as a window of time, by rule, against an injected clock.

"The book I pasted a week ago" names a document by when it arrived (`docs/plan/a52-architecture.md` §2). The
store dates every paste with the wall clock (`docs.Doc.made_at`, decision 44.1), so a reference's date is a
filter over those dates. The phrase is turned into a window here, in code: the research note's warning is that an
8B model inventing windows *lowered* LongMemEval recall in 7 of 8 cells (`docs/research/27-document-memory.md`
§7, slice 2, item 2), and Qwen3-1.7B should not do date arithmetic.

The rules, as registered (the architecture, §2), in the zone of ``now``:

* "a week ago" -> 10 to 4 days back;
* "last week" -> the previous Monday to Sunday, one day of slack each side;
* "yesterday" -> the calendar day before today;
* "on Monday" (or "last Monday") -> the most recent Monday before today, the whole day;
* "in September" -> the most recent September that has begun (this month included), the whole month;
* "N days ago" and "N weeks ago" -> N units back, +/- 30 % of N units ("a couple of" is 2, "a few" 3);
* "the other day" -> 6 to 1 days back.

Added before test (A52's dev, 2026-10-06), because the weekday rule misread a day of the month: "on Wednesday the
12th" read as the last Wednesday, a week off or more. 10 of dev's 12 date-referenced RC probes name a day of the month,
and the 6 of them the dev s12 run read as a reference with a window all resolved to nothing or to the wrong document:

* "on the 12th" and "from the 12th" -> the most recent 12th up to today, the whole day;
* "Wednesday the 12th" (with or without "on" or "last") -> the most recent 12th that is a Wednesday, within a year;
  with none, the most recent 12th.

Nothing else is read: "this morning", "last month" and every other phrase return None, and the reference is then
resolved without a window. The first phrase in the text wins. A window is a soft prior: when no document falls
inside it, `docs.DocStore.resolve` widens it once (`Window.widen`) and the record says so.

``now`` is an aware ``datetime`` (`system.Mind.clock`), so a simulated session's own UTC offset is the zone its
dates are read in, and a run on the laptop and one on the VPS read a phrase alike. Standard library only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

DAY = timedelta(days=1)
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december")
# How a count is written before "days ago" or "weeks ago". "a couple of" and "a few" are read as 2 and 3.
COUNTS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "couple": 2, "few": 3}
# The +/- share of "N units ago", as registered.
SLACK = 0.3

_COUNT = r"(\d{1,3}|a\s+couple\s+of|a\s+few|" + "|".join(sorted(COUNTS, key=len, reverse=True)) + r")"
_NTH = r"(?:[1-9]|[12][0-9]|3[01])(?:st|nd|rd|th)"
# A day of the month comes before the bare weekday, so "on Wednesday the 12th" is read whole at the same place.
_PHRASE = re.compile(
    r"\b(?P<other>the\s+other\s+day)\b"
    r"|\b(?P<yesterday>yesterday)\b"
    r"|\b(?P<lastweek>last\s+week)\b"
    r"|\b(?P<count>" + _COUNT + r")\s+(?P<unit>days?|weeks?)\s+ago\b"
    r"|\b(?:(?:on|last)\s+)?(?P<dayname>" + "|".join(WEEKDAYS) + r")\s+the\s+(?P<daynth>" + _NTH + r")\b"
    r"|\b(?:on|from)\s+the\s+(?P<nth>" + _NTH + r")\b"
    r"|\b(?:on|last)\s+(?P<weekday>" + "|".join(WEEKDAYS) + r")\b"
    r"|\bin\s+(?P<month>" + "|".join(MONTHS) + r")\b",
    re.IGNORECASE)
# How far back a weekday and a day of the month are matched together ("Wednesday the 12th"), in months.
NTH_MONTHS = 12


@dataclass(frozen=True)
class Window:
    """A span of time ``[lo, hi)``, both aware, and the phrase it was read from. ``widened`` says the resolver
    has widened it once already (`widen`)."""

    lo: datetime
    hi: datetime
    phrase: str
    widened: bool = False

    def __contains__(self, when) -> bool:
        """``when`` (unix seconds or an aware ``datetime``) inside the window."""
        t = when.timestamp() if isinstance(when, datetime) else float(when)
        return self.lo.timestamp() <= t < self.hi.timestamp()

    def widen(self) -> "Window":
        """The same window with its own length added on each side: the one widening a soft prior allows."""
        span = self.hi - self.lo
        return Window(self.lo - span, self.hi + span, self.phrase, widened=True)

    def record(self) -> dict:
        """The window as an artefact holds it: ISO strings with their offsets."""
        return {"phrase": self.phrase, "lo": self.lo.isoformat(), "hi": self.hi.isoformat(), "widened": self.widened}


def _midnight(when: datetime) -> datetime:
    return when.replace(hour=0, minute=0, second=0, microsecond=0)


def _day_of_month(today: datetime, n: int, weekday: int | None) -> datetime:
    """The most recent day ``n`` of a month up to ``today`` (a midnight, in its zone) that falls on ``weekday`` when
    one is given and one does within `NTH_MONTHS` months back; otherwise the most recent day ``n``."""
    year, month, first = today.year, today.month, None
    for _ in range(NTH_MONTHS + 1):
        try:
            day = today.replace(year=year, month=month, day=n)
        except ValueError:          # no such day in that month: the 31st of April
            day = None
        if day is not None and day <= today:
            first = first or day
            if weekday is None or day.weekday() == weekday:
                return day
        year, month = (year - 1, 12) if month == 1 else (year, month - 1)
    return first


def _count(text: str) -> int:
    """A count as `_COUNT` matched it: digits, a word of `COUNTS`, "a couple of" or "a few"."""
    word = " ".join(str(text).lower().split())
    if word.isdigit():
        return int(word)
    return COUNTS[{"a couple of": "couple", "a few": "few"}.get(word, word)]


def parse_when(text: str, now: datetime) -> Window | None:
    """The first date phrase of ``text`` as a `Window`, read in ``now``'s zone, or None when there is none.

    ``now`` must be aware: a naive time has no zone to read "yesterday" in, and the machine's own would make the
    same turn mean different days on the laptop and on the VPS."""
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError(f"parse_when needs an aware datetime for now, got {now!r}")
    found = _PHRASE.search(str(text).replace("’", "'"))
    if found is None:
        return None
    phrase = " ".join(found.group(0).lower().split())
    today = _midnight(now)
    if found.group("other"):
        return Window(now - 6 * DAY, now - DAY, phrase)
    if found.group("yesterday"):
        return Window(today - DAY, today, phrase)
    if found.group("lastweek"):
        monday = today - today.weekday() * DAY
        return Window(monday - 7 * DAY - DAY, monday + DAY, phrase)
    if found.group("count"):
        n = _count(found.group("count"))
        unit = 7 * DAY if found.group("unit").lower().startswith("week") else DAY
        if n == 1 and unit == 7 * DAY:
            return Window(now - 10 * DAY, now - 4 * DAY, phrase)
        back = n * unit
        return Window(now - back - SLACK * back, now - back + SLACK * back, phrase)
    if found.group("daynth") or found.group("nth"):
        n = int(re.match(r"\d+", found.group("daynth") or found.group("nth")).group(0))
        named = found.group("dayname")
        day = _day_of_month(today, n, None if named is None else WEEKDAYS.index(named.lower()))
        return Window(day, day + DAY, phrase)
    if found.group("weekday"):
        want = WEEKDAYS.index(found.group("weekday").lower())
        back = (today.weekday() - want) % 7 or 7
        day = today - back * DAY
        return Window(day, day + DAY, phrase)
    month = MONTHS.index(found.group("month").lower()) + 1
    year = now.year if month <= now.month else now.year - 1
    start = today.replace(year=year, month=month, day=1)
    end = start.replace(year=year + 1, month=1) if month == 12 else start.replace(month=month + 1)
    return Window(start, end, phrase)


__all__ = ["COUNTS", "DAY", "MONTHS", "NTH_MONTHS", "SLACK", "WEEKDAYS", "Window", "parse_when"]
