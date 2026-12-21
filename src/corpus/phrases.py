"""Exact wording for facts. Code decides every number's surface form; the LLM copies it."""

from datetime import date

from .facts import Duration

ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = [
    "_",
    "_",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
]
SINGULAR = {
    "days": "day",
    "weeks": "week",
    "fortnights": "fortnight",
    "months": "month",
    "years": "year",
}


def words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return TENS[tens] + (f"-{ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{ONES[hundreds]} hundred" + (f" and {words(rest)}" if rest else "")
    raise ValueError(f"{n} out of range")


def duration(d: Duration) -> str:
    unit = SINGULAR[d.unit] if d.value == 1 else d.unit
    match d.style:
        case "digits":
            return f"{d.value} {unit}"
        case "words":
            return f"{words(d.value)} {unit}"
        case "words_and_digits":
            return f"{d.value} ({words(d.value)}) {unit}"


def ordinal(n: int) -> str:
    suffix = (
        "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    )
    return f"{n}{suffix}"


def calendar_date(d: date, ordinal_day: bool) -> str:
    day = ordinal(d.day) if ordinal_day else str(d.day)
    return f"{day} {d.strftime('%B')} {d.year}"
