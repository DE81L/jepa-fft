"""jepa.mind.dates: a told date phrase resolved by rule against the day it was said, and written in beside it.

The cases are A55 dev's own sentences (the misses R3 made, and the traps the review found), then the rules one by one.
A wrong date misleads where a missing one only leaves the phrase, so the traps -- a past weekday, "the raffle on
Saturday raised", "since Christmas", "june the 18th to the 20th", "4:15 on the 12th ... they said" -- matter as much
as the hits. numpy-free."""
from __future__ import annotations

import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jepa.mind import dates as D  # noqa: E402

UTC = timezone.utc


def at(y, m, d):
    return datetime(y, m, d, 10, 0, tzinfo=UTC)


def days(text, said):
    return [d for _, d in D.resolve(text, said)]


@pytest.mark.parametrize("text, said, want", [
    ("driving test is a fortnight today, send help", at(2026, 2, 17), [date(2026, 3, 3)]),
    ("Our son's bringing the grandsons down Saturday week for a fortnight", at(2026, 7, 24), [date(2026, 8, 1)]),
    ("The inspector of food hygiene comes on Monday week, I am nervous like a cat.", at(2026, 11, 5),
     [date(2026, 11, 16)]),
    ("The upholsterers' guild exam is three weeks today and I'm bricking it", at(2026, 1, 8), [date(2026, 1, 29)]),
    ("my cataract operation is on 14 April, and the follow-up appointment is ten days after that.", at(2026, 3, 11),
     [date(2026, 4, 14), date(2026, 4, 24)]),
    ("Thorben has the orthodontist in exactly ten days, the brace comes off", at(2026, 12, 4), [date(2026, 12, 14)]),
    ("also doing the st davids day parade w the uni brass band", at(2026, 2, 10), [date(2026, 3, 1)]),
    ("taking Bastiaan's mum out for lunch on Burns Night", at(2026, 1, 8), [date(2026, 1, 25)]),
    ("my dentist appointment is on Thursday at 3pm with Dr Okafor.", at(2026, 10, 26), [date(2026, 10, 29)]),
    ("It's at half eleven on the 13th, at the little bakery", at(2026, 6, 2), [date(2026, 6, 13)]),
])
def test_a55_devs_phrases_resolve_to_the_day_meant(text, said, want):
    assert days(text, said) == want


@pytest.mark.parametrize("text, said, want", [
    # Past weekdays are left alone, whatever else the sentence holds.
    ("we went to the coast on Monday and it rained", at(2026, 10, 28), []),
    ("the raffle on Saturday raised £212, which for our lot is a small fortune", at(2026, 7, 20), []),
    ("The car boot on Sunday brought in another £95, mostly from Merryn's jam.", at(2026, 7, 28), []),
    ("see you next Friday", at(2026, 10, 28), []),                                # ambiguous, never read
    ("Merryn's jam stall on Sunday, and Ines's cake", at(2026, 7, 28), []),       # a possessive is no tense
    # A holiday: the one just gone when it is recent (in January), the coming one when months off, whatever the tense
    # of the telling; and composed with a span in front of it.
    ("he has lost the key twice since Christmas", at(2026, 1, 5), [date(2025, 12, 25)]),
    ("I bought already my ticket to Sao Paulo for Christmas", at(2026, 11, 2), [date(2026, 12, 25)]),
    ("damaris's hen do is on bonfire night", at(2026, 3, 10), [date(2026, 11, 5)]),
    ("the housewarming is going to be the day after Bonfire Night", at(2026, 7, 4), [date(2026, 11, 6)]),
    # Anchored on the sentence's previous date: a range's end, "in a fortnight after that", "two days before the play";
    # and a bare "one day later" is not read (it says what changed).
    ("the boat's coming out on Monday the 6th of July, and it goes back in a fortnight after that.", at(2026, 6, 16),
     [date(2026, 7, 6), date(2026, 7, 20)]),
    ("Natsuki's play is Thursday 26th of March, and parents' evening is two days before the play.", at(2026, 3, 15),
     [date(2026, 3, 26), date(2026, 3, 24)]),
    ("now I fly 13 December, one day later", at(2026, 11, 9), [date(2026, 12, 13)]),
    ("my contract finish six weeks from this Monday", at(2026, 7, 4), [date(2026, 8, 17)]),
    ("darts final is the last saturday in may, were in it!!", at(2026, 5, 6), [date(2026, 5, 30)]),
    # The blind review's catches (2026-10-26): a contrast is no range; a month elsewhere in the sentence may be a bare
    # day's; a figure, a span, an ordinal of something else and a custom are no day.
    ("rota changed again ffs, nights start the 18th now not the 16th", at(2026, 2, 5),
     [date(2026, 2, 18), date(2026, 2, 16)]),
    ("another June booking, the 27th", at(2026, 4, 20), []),
    ("marrying Baldwin in September, which somehow already feels like tomorrow", at(2026, 6, 2), []),
    ("too much driving in one week for my back", at(2026, 3, 19), []),
    ("we drove it in three days, no stops", at(2026, 3, 19), []),
    ("halfway thru the 2nd song i forgot the words", at(2026, 4, 25), []),
    ("our Christmas dinners are full of stories", at(2026, 10, 1), []),
    ("every year she sends us the same Christmas cake", at(2026, 6, 7), []),
    ("lucettes birthday is bonfire night so she always says the fireworks are for her", at(2026, 5, 3),
     [date(2026, 11, 5)]),
    # A month-date with no year is the nearer one, read only where the tense agrees (A57 dev, LongMemEval: users tell
    # of days gone). Arranging and reporting verbs ("got tickets", "has been moved to") are no tense of the event.
    ("I submitted my application to the exchange program on February 10th and got accepted on March 20th",
     at(2023, 4, 19), [date(2023, 2, 10), date(2023, 3, 20)]),
    ("I went to an amazing Imagine Dragons concert recently, it was at the Xfinity Center on June 15th", at(2023, 5, 24),
     []),
    ("I've got tickets to see the Jonas Brothers at the TD Garden on July 17th", at(2023, 5, 24), [date(2023, 7, 17)]),
    ("my cataract operation has been moved to 23 March, owing to a cancellation", at(2026, 3, 1), [date(2026, 3, 23)]),
    ("got a viewing for a flat on gostwick st, sat the 14th at 11", at(2026, 2, 9), [date(2026, 2, 14)]),
    ("I helped out at the church's annual holiday food drive on December 10th", at(2024, 1, 10), [date(2023, 12, 10)]),
    ("we are going on 10 August", at(2026, 1, 9), []),                         # a plan, and August gone is nearer
    ("10 August, the street party, bunting everywhere", at(2026, 2, 9), []),   # six months either way: either year
    # The A57 review's catches: a vague or approximate span names no day, and a date restated is read once.
    ("started it about three weeks ago on a Sunday afternoon", at(2023, 5, 29), []),
    ("I did a Bible study on this at my church a few weeks ago, on December 17th", at(2024, 1, 10),
     [date(2023, 12, 17)]),
    ("I went grocery shopping last Saturday, exactly a week ago, and spent around $120", at(2023, 5, 26),
     [date(2023, 5, 20)]),
    ("joined the group three weeks ago and I love it", at(2023, 5, 28), [date(2023, 5, 7)]),   # an exact count is read
    # A near day of the month is a plan whatever the tense of the telling, and a range keeps its month. A bare one
    # further off can take its month from the conversation, so it is not read: the Bristol dates were June's.
    ("4:15 on the 12th, no food after lunch they said", at(2026, 5, 3), [date(2026, 5, 12)]),
    ("we got a gig at pelican cellar on the 27th", at(2026, 2, 10), []),
    ("bristol emailed, they messed up the dates, guest spot is the 25th to the 27th now", at(2026, 5, 10), []),
    ("got a guest spot at a studio in bristol, june the 18th to the 20th", at(2026, 5, 6),
     [date(2026, 6, 18), date(2026, 6, 20)]),
    # A weekday written with the date settles the year, and the whole phrase is read once.
    ("I have agreed to give a talk to the Probus club on Thursday 26 March.", at(2026, 3, 3), [date(2026, 3, 26)]),
    ("my talk at the aquarium on Thursday 30 April is about seals", at(2026, 4, 8), [date(2026, 4, 30)]),
    ("the party is on the 3rd of December", at(2026, 10, 28), [date(2026, 12, 3)]),
    # The weekday settles which 12th: the Monday one just gone; a Friday the 12th within three months either way is
    # none, so it is a slip, and no date beats a guess months off.
    ("Monday the 12th", at(2026, 10, 28), [date(2026, 10, 12)]),
    ("Friday the 12th", at(2026, 10, 28), []),
    ("may the 4th be with you", at(2026, 10, 28), []),
    ("the 31st of April", at(2026, 10, 28), []),
])
def test_the_traps_are_left_alone_or_read_right(text, said, want):
    assert days(text, said) == want


def test_each_rule_counts_from_the_day_said():
    wed = at(2026, 10, 28)                                       # a Wednesday
    cases = {"tomorrow": 1, "yesterday": -1, "the day after tomorrow": 2, "the day before yesterday": -2,
             "a fortnight tomorrow": 15, "two weeks today": 14, "in three days' time": 3, "in a fortnight": 14,
             "in 10 days": 10, "two days ago": -2, "a fortnight ago": -14, "5 days from now": 5,
             "this Friday": 2, "last Wednesday": -7, "last Monday": -2,
             "a week on Saturday": 10, "Saturday fortnight": 17, "a fortnight on Saturday": 17}
    for text, ahead in cases.items():
        assert days(text, wed) == [wed.date() + timedelta(days=ahead)], text
    assert days("this Wednesday", wed) == []                     # said on a Wednesday: today, or a week on?
    assert days("meet on 3 December 2025, a Wednesday", wed) == [date(2025, 12, 3)]      # a year written is that year
    assert days("ten days later", wed) == []                                             # "later" than nothing
    assert days("The op is on 2 May. The check is ten days after that.", at(2026, 4, 8)) == [date(2026, 5, 2)]


def test_the_words_are_kept_and_the_day_written_beside_them():
    said = at(2026, 2, 17)
    text = "driving test is a fortnight today, send help"
    assert D.annotate(text, said) == "driving test is a fortnight today [= Tuesday 3 March 2026], send help"
    assert D.annotate("nothing to resolve here", said) == "nothing to resolve here"
    assert D.annotate(text, said).replace(" [= Tuesday 3 March 2026]", "") == text      # only the day is added
    # A span in front is written out with the day it ends on, so nobody counts it twice.
    assert D.annotate("my contract finish six weeks from this Monday", at(2026, 7, 4)) == \
        "my contract finish six weeks from this Monday [= Monday 17 August 2026, six weeks from Monday 6 July 2026]"
    assert D.resolve("the day after Bonfire Night", at(2026, 7, 4)) == [("the day after Bonfire Night",
                                                                         date(2026, 11, 6))]
    curly = "the grandsons come down Saturday week, Bastiaan’s mum too"               # a curly apostrophe stays curly
    assert D.annotate(curly, at(2026, 7, 24)) == \
        "the grandsons come down Saturday week [= Saturday 1 August 2026], Bastiaan’s mum too"
    with pytest.raises(ValueError):
        D.annotate(text, datetime(2026, 2, 17))                                         # a naive time has no day
