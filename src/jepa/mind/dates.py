"""Told dates resolved by rule, so the model never does the arithmetic (`docs/research/27-document-memory.md` §1.4:
"Qwen3-1.7B should not do the date arithmetic"; every TempEval-3 normaliser was rule-based, `tempeval3-2013`).

A person says when something is relative to the day they say it: "the driving test is a fortnight today", "our son's
bringing the grandsons down Saturday week", "the inspector comes on Monday week". The exchange store keeps the words
and the day they were said (`simple.ExchangeStore`), so the day meant is a matter of rule. On A55 dev, R3 read each of
those three a day or weeks off. `annotate` writes the day in after the phrase, in square brackets -- "a fortnight
today [= Tuesday 3 March 2026]" -- and changes nothing else: the words are shown as they were said, with the date
beside them, and only where the phrase fixes one day:

* "tomorrow", "the day after tomorrow", "yesterday", "the day before yesterday";
* "a fortnight today", "N weeks today" (or tomorrow): 14 or 7N days on (one more for tomorrow);
* "<weekday> week" and "a week on <weekday>": the <weekday> after the coming one; "<weekday> fortnight" and "a
  fortnight on <weekday>": a week later still;
* "in N days" or "in N weeks" (and "in a fortnight", "in exactly ten days"), "N days from now": N days or 7N on;
  "N days ago": back; "ten days after that", "(in) a fortnight after that" or "two days before the play": counted from
  the day the sentence's previous phrase fixed. A bare "one day later" is not read: "now I fly 13 December, one day
  later" says what changed, not a day after the 13th;
* a span in front of a phrase that fixes a day moves it, and the two are read whole: "six weeks from this Monday",
  "two days before the 14th", "the day after Bonfire Night";
* "the first/second/third/fourth/last <weekday> in <month>": that day of the next such month not yet past;
* "last <weekday>": the latest one before the day said; "this <weekday>": the coming one (said on that weekday it is
  today to some and a week on to others, so it is not read);
* "on <weekday>" and "<weekday> at <time>" in a sentence about what is to come (`_FUTURE`, and none of `_PAST`): the
  coming one, the day said excluded;
* "<Nth> <month>" (or "<month> <Nth>") with no year: the nearer of the next and the latest, within `FAR`, read only
  where the tense of the event agrees (`_dated`; "I submitted it on February 10th" said in April is the February gone,
  "the operation has been moved to 23 March" the March to come: a reporting or arranging verb is no tense of the
  event). A bare "the <Nth>" only when the next one is under `NEAR` ahead, with the tense agreeing (or counting from a
  date earlier in its sentence): its month can come from the conversation. Written with its weekday ("Thursday 26 March",
  "Tuesday the 22nd", within three months), the next such day on that weekday, else the latest: the weekday settles
  the month or the year. A date with its year is that date;
* the fixed days of the year in `HOLIDAYS`: the next one in a sentence about what is to come, the latest in one about
  what has been, and with no tense the latest only when it is recent and nearer ("since Christmas" said on 5 January),
  else the next (`_nearer`).

"Next Friday" is not resolved: some mean the coming Friday by it and some the one after. A weekday in a sentence about
the past, or with no cue either way, is not resolved either. ``said`` is the aware time the words were said; its
date, in its own zone, is the day everything is counted from. Standard library only.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

from .when import COUNTS, MONTHS, WEEKDAYS, _count

DAY = timedelta(days=1)
RECENT = timedelta(days=60)          # a holiday this far back, with no tense to say otherwise, is the one just gone
NEAR = timedelta(days=14)            # a bare "the 12th" this far ahead is this month's or the next's beyond doubt
FAR = timedelta(days=150)            # "10 August" said in February, five months off either way, could be either year
# The fixed days of the year A55's British speakers name: each as it is typed (an apostrophe optional, "saint" or
# "st" or "st."), and its date (month, day). A longer name is tried before one it holds ("christmas eve").
_SAINT = r"(?:st\.?|saint)\s+"
HOLIDAYS = {r"new\s+year'?s\s+eve": (12, 31), r"new\s+year'?s(?:\s+day)?": (1, 1), r"burns\s+night": (1, 25),
            r"(?:" + _SAINT + r")?valentine'?s(?:\s+day)?": (2, 14), _SAINT + r"david'?s\s+day": (3, 1),
            _SAINT + r"patrick'?s\s+day": (3, 17), r"april\s+fools?'?\s+day": (4, 1),
            _SAINT + r"george'?s\s+day": (4, 23), r"midsummer'?s?\s+day": (6, 24), r"hallowe'?en": (10, 31),
            r"bonfire\s+night": (11, 5), r"guy\s+fawkes'?\s+night": (11, 5), r"remembrance\s+day": (11, 11),
            _SAINT + r"andrew'?s\s+day": (11, 30), r"christmas\s+eve": (12, 24), r"boxing\s+day": (12, 26),
            r"christmas(?:\s+day)?": (12, 25), r"hogmanay": (12, 31),
            r"(?:the\s+)?longest\s+day(?:\s+of\s+the\s+year)?": (6, 21),
            r"(?:the\s+)?shortest\s+day(?:\s+of\s+the\s+year)?": (12, 21)}

_WD = "|".join(WEEKDAYS)
_MON = "|".join(MONTHS)
_N = r"(?:\d{1,3}|a\s+couple\s+of|a\s+few|" + "|".join(sorted(COUNTS, key=len, reverse=True)) + r")"
_NTH = r"(?:[1-9]|[12][0-9]|3[01])(?:st|nd|rd|th)"
_DOM = r"(?:[1-9]|[12][0-9]|3[01])(?:st|nd|rd|th)?"     # beside a month's name, "3 December" is a date too
_HOL = "|".join(f"(?:{rx})" for rx in HOLIDAYS)
# "The 2nd song", "the 3rd time": an ordinal before one of these is not a day of the month.
_ORDINAL_NOUNS = ("songs?|times?|rounds?|floors?|places?|years?|grades?|tries|try|attempts?|goes|go|halfs?|halves|"
                  "quarters?|matches|match|games?|races?|legs?|laps?|stages?|chapters?|pages?|books?|episodes?|series|"
                  "seasons?|generations?|century|birthdays?|anniversary|anniversaries|child|children|kids?|sons?|"
                  "daughters?|babies|baby|rows?|seats?|steps?|holes?|sets?|innings|periods?|terms?|lessons?|class|"
                  "classes|choices?|options?|items?|questions?|points?|rules?|wife|husband|doses?|jabs?|shots?|"
                  "bottles?|glass|glasses|cups?|courses?|person|people|one|ones|week|month|day")
# A holiday named before one of these, or in a sentence about every year, is the custom, not a day.
_HABIT_NOUNS = re.compile(r"\s+(?:dinners|cakes?|trees?|cards?|presents?|jumpers?|markets?|lights|songs?|films?|"
                          r"carols?|crackers?|decorations|stockings?|pudding|shopping|adverts?)\b", re.I)
_HABITUAL = re.compile(r"\b(?:every|each)\s+(?:year|christmas|new\s+year|easter)\b", re.I)
_MONTH_WORD = re.compile(r"\b(?:" + "|".join(MONTHS) + r")\b", re.I)
# The words that join a range's ends: after one, a bare "the 20th" counts from the date before it.
_RANGE = re.compile(r"\s*(?:to|till|until|thru|through|and|-|–|—)\s*", re.I)
# A date set off right after another, restating it ("last Saturday, exactly a week ago"): read once, at the first.
_APPOSED = re.compile(r"\s*,\s*(?:exactly|precisely|that\s+is|i\.e\.,?|so)?\s*", re.I)
# The specific before the general: at one place the first alternative that matches wins, and a phrase that holds a
# shorter one ("on Saturday week" holds "on Saturday") is listed before it.
_PHRASE = re.compile(
    r"\b(?P<rel>a\s+fortnight|(?P<rel_n>" + _N + r")\s+weeks?)\s+(?P<rel_day>today|tonight|tomorrow)\b"
    r"|\bthe\s+day\s+(?P<twice>after\s+tomorrow|before\s+yesterday)\b"
    r"|\b(?:a\s+(?P<onfort>fortnight|week)\s+on\s+|(?:on\s+)?)(?P<span_wd>" + _WD + r")(?(onfort)|\s+(?P<span>week|fortnight))\b"
    r"|\b(?:(?:on|from)\s+)?(?:(?P<nm_wd>" + _WD + r"),?\s+)?(?:the\s+)?(?P<nm_n>" + _DOM + r")\s+(?:of\s+)?"
    r"(?P<nm_m>" + _MON + r")(?:,?\s+(?P<nm_y>\d{4}))?\b"
    r"|\b(?:(?:on|from)\s+)?(?:(?P<mn_wd>" + _WD + r"),?\s+)?(?P<mn_m>" + _MON + r")\s+(?:the\s+)?(?P<mn_n>" + _DOM + r")"
    r"(?:,?\s+(?P<mn_y>\d{4}))?\b"
    r"|\b(?:on\s+)?(?P<dn_wd>" + _WD + r")\s+(?:the\s+)?(?P<dn_n>" + _NTH + r")\b"
    r"|\b(?:on\s+|from\s+)?the\s+(?P<nth>" + _NTH + r")\b(?!\s+(?:" + _ORDINAL_NOUNS + r")\b)"
    r"|\b(?:in\s+)?(?:(?P<aft_fort>a\s+fortnight)|(?P<aft_n>" + _N + r")\s+(?P<aft_unit>days?|weeks?))\s+"
    r"(?P<aft_dir>after|before)\s+(?:that|then|this|it|the\s+(?!\d)\w+)\b"
    r"|\bin\s+(?:exactly\s+|just\s+|only\s+)?(?:(?P<in_fort>a\s+fortnight)|(?P<in_n>" + _N + r")\s+"
    r"(?P<in_unit>days?|weeks?))(?:'?s?\s+time)?\b"
    r"|\b(?:the\s+)?(?P<ord>first|second|third|fourth|last)\s+(?P<ord_wd>" + _WD + r")\s+(?:in|of)\s+"
    r"(?P<ord_m>" + _MON + r")\b"
    r"|\b(?P<fn_n>" + _N + r")\s+(?P<fn_unit>days?|weeks?)\s+from\s+(?:now|today)\b"
    r"|\b(?:(?P<ago_fort>a\s+fortnight)|(?P<ago_n>" + _N + r")\s+(?P<ago_unit>days?|weeks?))\s+ago\b"
    r"|\b(?P<tomorrow>tomorrow)\b|\b(?P<yesterday>yesterday)\b"
    r"|\blast\s+(?P<last_wd>" + _WD + r")\b|\bthis\s+(?P<this_wd>" + _WD + r")\b"
    r"|\b(?P<hol>" + _HOL + r")\b"
    r"|\b(?:on\s+(?P<on_wd>" + _WD + r")|(?P<at_wd>" + _WD + r")(?=\s+at\s+\d))\b(?!,?\s+(?:the\s+)?\d)",
    re.IGNORECASE)
# A sentence about what is to come, and one about what has been: the cues a bare weekday, and a date with no year, are
# read by. "'s" alone is no cue: it is as often a possessive ("Merryn's jam") as an "is".
_FUTURE = re.compile(r"\b(?:is|are|will|going\s+to|gonna|due|appointment|meeting|coming|comes|arrives?|starts?|"
                     r"leaves?|need\s+to|have\s+to|plan(?:ning)?|until|till|booked|scheduled|planned|arranged|"
                     r"(?:it|that|he|she|there|what|who)'s|(?:we|they|you)'re|\w+'ll)\b", re.I)
# A miss leaves the raw phrase; a wrong day misleads. So any sign of the past -- an irregular past form, or a word in
# "-ed" that is not one of the plan words above -- keeps a bare weekday unread.
_IRREGULAR = ("was were went did had came left saw met got took made said told rang ran bought brought caught thought "
              "taught sold held felt kept lost meant paid put read sat sent slept spent stood threw woke won wrote gave "
              "knew became began broke chose drank drove ate fell flew forgot froze grew hid hit hurt let rode rose "
              "sang sank shook shot shut spoke stole swam tore wore heard found").split()
_PAST = re.compile(r"\b(?:" + "|".join(_IRREGULAR) + r"|ago|yesterday|last|used\s+to|"
                   r"(?!(?:booked|scheduled|planned|arranged|supposed|expected|invited|need|feed|seed|bed|red|shed|"
                   r"wed|bred|fed|led|sped|bled|fled|indeed|speed|weed)\b)[a-z]+ed)\b", re.I)
# The past of the event, not of the telling: a verb that reports or arranges ("they said", "she emailed", "we got a
# gig", "I sent the form") is as often about a day to come. A date with no year is read by this.
_TELLING = ("said told rang called emailed wrote texted messaged mentioned asked confirmed replied got sent heard "
            "found moved changed postponed rescheduled delayed fixed set bought cancelled put pushed brought "
            "sat").split()                  # "sat the 14th" is a Saturday as often as a sitting
_PAST_EVENT = re.compile(r"\b(?:" + "|".join(w for w in _IRREGULAR if w not in _TELLING) + r"|ago|yesterday|"
                         r"last|used\s+to|recently|"
                         r"(?!(?:" + "|".join(_TELLING) + r"|booked|scheduled|planned|arranged|supposed|expected|"
                         r"invited|need|feed|seed|bed|red|shed|wed|bred|fed|led|sped|bled|fled|indeed|speed|weed)\b)"
                         r"[a-z]+ed)\b", re.I)


def _coming(day: date, weekday: int, *, today_counts: bool) -> date:
    """The first ``weekday`` after ``day`` (``day`` itself when it is one and ``today_counts``)."""
    ahead = (weekday - day.weekday()) % 7
    return day + (ahead if ahead or today_counts else 7) * DAY


def _next_nth(day: date, n: int, *, weekday: int | None = None, month: int | None = None,
              tries: int | None = None, back: bool = False) -> date | None:
    """The first day ``n`` of a month (of ``month`` when given) on or after ``day`` -- with ``back``, the latest on or
    before it -- falling on ``weekday`` when given; ``tries`` months are looked at (a year by default), and with a
    weekday none of them on it is None."""
    year, mon, first = day.year, day.month, None
    step = -1 if back else 1
    for _ in range(tries or (13 if month is None else 2)):
        m = mon if month is None else month
        try:
            cand = date(year, m, n)
        except ValueError:                          # no 31st of April
            cand = None
        if cand is not None and (cand <= day if back else cand >= day):
            first = first or cand
            if weekday is None or cand.weekday() == weekday:
                return cand
        if month is None:
            mon += step
            year, mon = (year + 1, 1) if mon == 13 else (year - 1, 12) if mon == 0 else (year, mon)
        else:
            year += step
    return None if weekday is not None else first


def _upcoming(sentence: str) -> bool:
    """A sentence about what is to come: a cue of `_FUTURE` and none of `_PAST`. Only a bare weekday is read by it. On
    A55 dev a day of the month was always a plan whatever the tense of the telling ("we got a gig on the 27th", "4:15
    on the 12th ... they said"), and the tense read those dates a month back."""
    return bool(_FUTURE.search(sentence)) and not _PAST.search(sentence)


def _nearer(day: date, n: int, sentence: str, **kw) -> date | None:
    """A holiday named (day ``n`` of ``month``): the next one in a sentence about what is to come, the latest in one
    about what has been, and otherwise the latest only when it is under `RECENT` back and nearer than the next ("since
    Christmas" on 5 January), else the next: on A55 a holiday months off was a plan ("the hen do is on bonfire night"
    in March, "a flight to Brazil at Christmas" in May)."""
    ahead, behind = _next_nth(day, n, **kw), _next_nth(day, n, back=True, **kw)
    future, past = bool(_FUTURE.search(sentence)), bool(_PAST.search(sentence))
    if behind is None or (future and not past):
        return ahead
    # The past only reaches a recent one: the tense is the telling's as often as the day's ("I bought my ticket for
    # Christmas", in November, is this Christmas).
    if ahead is None or ((day - behind) <= RECENT and ((past and not future) or (day - behind) < (ahead - day))):
        return behind
    return ahead


def _agreed(day: date, got: date | None, sentence: str) -> date | None:
    """``got`` when the sentence's tense does not say the other way: a day to come in a sentence about an event gone
    ("I went to a concert on June 15th", said in May), or a day gone in one about what is to come, is unread."""
    if got is None:
        return None
    past, future = bool(_PAST_EVENT.search(sentence)), bool(_FUTURE.search(sentence))
    if (got > day and past and not future) or (got < day and future and not past):
        return None
    return got


def _dated(day: date, n: int, month: int, sentence: str) -> date | None:
    """"February 10th", "3 December" with no year: the nearer of the next and the latest, within `FAR`, when the tense
    agrees (`_agreed`). On A55 every one was a plan weeks ahead; on LongMemEval most were events weeks back ("I
    submitted my application on February 10th", said in April), and the next one was a year off. None of either set
    lay beyond four months."""
    ahead, behind = _next_nth(day, n, month=month), _next_nth(day, n, month=month, back=True)
    near = [d for d in (ahead, behind) if d is not None and abs(d - day) <= FAR]
    if not near:
        return None
    return _agreed(day, min(near, key=lambda d: (abs(d - day), d < day)), sentence)


def _named(day: date, n: int, weekday: int, **kw) -> date | None:
    """A day of the month written with its weekday ("Thursday 26 March", "Tuesday the 22nd"): the next one that falls
    on that weekday, else the latest that does. The weekday settles which month or year is meant."""
    return _next_nth(day, n, weekday=weekday, **kw) or _next_nth(day, n, weekday=weekday, back=True, **kw)


def _ordinal(day: date, which: str, weekday: int, month: int) -> date:
    """"The last Saturday in May", "the first Monday of June": that day of the next such month on or after ``day``
    whose day is not yet past (this year's, else next year's)."""
    for year in (day.year, day.year + 1):
        if which == "last":
            end = date(year + (month == 12), month % 12 + 1, 1) - DAY
            got = end - ((end.weekday() - weekday) % 7) * DAY
        else:
            first = date(year, month, 1)
            got = first + ((weekday - first.weekday()) % 7 + 7 * ("first second third fourth".split().index(which))) * DAY
        if got >= day:
            return got
    return got


# "Six weeks from this Monday", "two days before the 14th", "the day after Bonfire Night": a span in front of a phrase
# that fixes a day moves that day by the span.
_COMPOSE = re.compile(r"(?:\b(?P<n>" + _N + r")\s+(?P<unit>days?|weeks?)|\b(?P<fort>a\s+fortnight)|\bthe\s+(?P<one>day))"
                      r"\s+(?P<dir>from|after|before)\s+$", re.I)


def _vague(m: re.Match, n_group: str, text: str) -> bool:
    """A span that names no day: "a few weeks ago", "a couple of days", or a count with "about", "around" or "like"
    before it ("about three weeks ago on a Sunday" was a Sunday, 22 days back, on A57 dev). Fixed at a day, it invents
    a precision the person never gave."""
    count = " ".join((m.group(n_group) or "").lower().split())
    return count in ("a few", "a couple of", "several") or bool(
        re.search(r"\b(?:about|around|roughly|nearly|almost|over|some|maybe|probably|like|or\s+so)\s+$",
                  text[max(0, m.start() - 16):m.start()], re.I))


def _days(m: re.Match, n_group: str, unit_group: str) -> int:
    n = _count(m.group(n_group))
    return n * (7 if m.group(unit_group).lower().startswith("week") else 1)


def _sentence(text: str, at: int) -> str:
    """The sentence of ``text`` that holds position ``at``: from the last stop before it to the next one."""
    start = max(text.rfind(c, 0, at) for c in ".!?\n") + 1
    ends = [i for i in (text.find(c, at) for c in ".!?\n") if i >= 0]
    return text[start:min(ends) if ends else len(text)]


def _resolve(m: re.Match, day: date, text: str, last: date | None = None, joined: bool = False) -> date | None:
    """The day ``m`` fixes, counted from ``day``; ``last`` is the day the sentence's previous phrase fixed, which "ten
    days after that" counts from (and without one it fixes nothing), and ``joined`` says only a range's word ("to",
    "till") stands between them."""
    g = m.group
    wd = lambda name: WEEKDAYS.index(name.lower())  # noqa: E731
    sentence = _sentence(text, m.start())
    if g("rel"):
        n = 14 if g("rel").lower().startswith("a fortnight") else 7 * _count(g("rel_n"))
        return day + (n + (g("rel_day").lower() == "tomorrow")) * DAY
    if g("twice"):
        return day + (2 if g("twice").lower().startswith("after") else -2) * DAY
    if g("span_wd"):
        weeks = 2 if (g("onfort") or g("span") or "").lower() == "fortnight" else 1
        return _coming(day, wd(g("span_wd")), today_counts=False) + 7 * weeks * DAY
    if g("dn_wd"):
        # Three such days of the month each way only: "Monday the 12th" with none of them on a Monday is a slip or
        # another month, and a guess months off misleads more than no date.
        return _named(day, int(re.match(r"\d+", g("dn_n")).group(0)), wd(g("dn_wd")), tries=3)
    if g("mn_m") == "may":                          # "it may the 4th..."? lower case, "may" is the verb
        return None
    if g("nm_n") or g("mn_n"):
        n = int(re.match(r"\d+", g("nm_n") or g("mn_n")).group(0))
        month = MONTHS.index((g("nm_m") or g("mn_m")).lower()) + 1
        year, named = g("nm_y") or g("mn_y"), g("nm_wd") or g("mn_wd")
        if year:                                    # a date written whole is that date
            try:
                return date(int(year), month, n)
            except ValueError:
                return None
        if named:
            return _named(day, n, wd(named), month=month)
        return _dated(day, n, month, sentence)
    if g("nth"):
        # After a later date in the same sentence, from that one: "june the 18th to the 20th" is 20 June. Alone, only
        # a near one: a bare "the 25th" can take its month from the conversation ("guest spot is the 25th to the 27th
        # now", said on 10 May about June), which one sentence does not show.
        # A range's end only after a range's word: in "nights start the 18th now not the 16th" the 16th is its own.
        # And a month named elsewhere in the sentence ("another June booking, the 27th") may be its month: unread.
        n = int(re.match(r"\d+", g("nth")).group(0))
        if last is not None and joined:
            return _next_nth(max(day, last), n)
        if _MONTH_WORD.search(sentence):
            return None
        got = _next_nth(day, n)
        return _agreed(day, got, sentence) if got is not None and got - day <= NEAR else None
    if g("in_fort") or g("in_n"):
        # "Too much driving in one week" is a span, as is any "in N days" in a sentence about what has been.
        if (g("in_n") or "").lower() == "one" or _PAST.search(sentence) or _vague(m, "in_n", text):
            return None
        return day + (14 if g("in_fort") else _days(m, "in_n", "in_unit")) * DAY
    if g("aft_fort") or g("aft_n"):
        n = 14 if g("aft_fort") else _days(m, "aft_n", "aft_unit")
        return None if last is None else last + (-n if g("aft_dir").lower() == "before" else n) * DAY
    if g("ord"):
        return _ordinal(day, g("ord").lower(), wd(g("ord_wd")), MONTHS.index(g("ord_m").lower()) + 1)
    if g("fn_n"):
        return None if _vague(m, "fn_n", text) else day + _days(m, "fn_n", "fn_unit") * DAY
    if g("ago_fort") or g("ago_n"):
        if _vague(m, "ago_n", text):
            return None
        return day - (14 if g("ago_fort") else _days(m, "ago_n", "ago_unit")) * DAY
    if g("tomorrow") or g("yesterday"):
        # "It feels like tomorrow", "as if it were yesterday": a figure, not a day.
        if re.search(r"\b(?:like|as\s+if(?:\s+it\s+(?:was|were))?|as\s+though)\s+$", text[max(0, m.start() - 24):m.start()],
                     re.I):
            return None
        return day + (DAY if g("tomorrow") else -DAY)
    if g("last_wd"):
        back = (day.weekday() - wd(g("last_wd"))) % 7 or 7
        return day - back * DAY
    if g("this_wd"):
        # Said on that very weekday, "this Saturday (coming)" is today to some and a week on to others: unread.
        return None if day.weekday() == wd(g("this_wd")) else _coming(day, wd(g("this_wd")), today_counts=False)
    if g("hol"):
        # "Our Christmas dinners", "every year the same Christmas cake": the custom, not a day.
        if _HABIT_NOUNS.match(text, m.end()) or _HABITUAL.search(sentence):
            return None
        month, dom = next(v for rx, v in HOLIDAYS.items() if re.fullmatch(rx, g("hol"), re.IGNORECASE))
        return _nearer(day, dom, sentence, month=month)
    if _upcoming(sentence):                         # a bare weekday only in a sentence about what is to come
        return _coming(day, wd(g("on_wd") or g("at_wd")), today_counts=False)
    return None


def stamp(day: date) -> str:
    """"Tuesday 3 March 2026", as `simple.when` writes a date (English names whatever the locale)."""
    return f"{WEEKDAYS[day.weekday()].title()} {day.day} {MONTHS[day.month - 1].title()} {day.year}"


def resolve(text: str, said: datetime) -> list[tuple[str, date]]:
    """Every phrase of ``text`` that fixes a day, left to right, with the day it fixes counted from ``said``'s date."""
    if not isinstance(said, datetime) or said.tzinfo is None or said.utcoffset() is None:
        raise ValueError(f"resolve needs the aware time the words were said, got {said!r}")
    norm = str(text).replace("’", "'")
    return [(norm[start:m.end()], got) for m, start, got, _ in _found(norm, said.date())]


def _found(text: str, day: date) -> list[tuple[re.Match, int, date, str | None]]:
    """Each phrase that fixes a day: its match, where the words it is read with begin, the day, and for a span in
    front ("six weeks from this Monday") how the day was reached ("six weeks from Monday 6 July 2026"), else None.
    ``last`` is the day the previous phrase fixed, in the same sentence only: "ten days after that" and a range's
    "the 20th" count from it, never across a full stop."""
    out, last, last_end = [], None, 0
    for m in _PHRASE.finditer(text):
        same = last is not None and not re.search(r"[.!?\n]", text[last_end:m.start()])
        if same and _APPOSED.fullmatch(text[last_end:m.start()]):
            continue                                # "last Saturday, exactly a week ago": one day said twice
        joined = same and bool(_RANGE.fullmatch(text[last_end:m.start()]))
        got = _resolve(m, day, text, last if same else None, joined)
        if got is None:
            continue
        start, how = m.start(), None
        span = _COMPOSE.search(text, max(last_end, m.start() - 40), m.start())
        if span is not None:                        # the span in front moves the day, and the phrase is read whole
            n = 1 if span.group("one") else 14 if span.group("fort") else _count(span.group("n")) * (
                7 if span.group("unit").lower().startswith("week") else 1)
            # Written out, so a reader does not count the span again from the date beside the phrase it ends on.
            how = f"{' '.join(span.group(0).split())} {stamp(got)}"
            got += (-n if span.group("dir").lower() == "before" else n) * DAY
            start = span.start()
        out.append((m, start, got, how))
        last, last_end = got, m.end()
    return out


def annotate(text: str, said: datetime) -> str:
    """``text`` with the day each of its date phrases fixes written in after it, "[= Tuesday 3 March 2026]"; a phrase
    that fixes none, and every other word, as it was."""
    if not isinstance(said, datetime) or said.tzinfo is None or said.utcoffset() is None:
        raise ValueError(f"annotate needs the aware time the words were said, got {said!r}")
    text = str(text)
    out, at = [], 0
    # Read with a typed apostrophe for a curly one (one character for one, so the places agree), written from the words
    # as they were.
    for m, _, got, how in _found(text.replace("’", "'"), said.date()):
        out += [text[at:m.end()], f" [= {stamp(got)}" + (f", {how}]" if how else "]")]
        at = m.end()
    return "".join(out) + text[at:]


__all__ = ["HOLIDAYS", "annotate", "resolve", "stamp"]
