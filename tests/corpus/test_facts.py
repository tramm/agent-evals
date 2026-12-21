import subprocess
import sys
from dataclasses import asdict
from datetime import date
from decimal import Decimal

import pytest

from corpus.facts import ConflictKind, Duration, check_facts, end_of_term, sample_facts
from corpus.ratecard import Category, RateCard, check_rate_card
from corpus.skeleton import Numbering, Skeleton, check_skeleton, roman, sample_skeleton

# Spec 2.4 allocation: every tag combination the corpus will ask for.
COMBOS: list[tuple[tuple[str, ...], ConflictKind | None]] = [
    (("baseline",), None),
    (("negation",), None),
    (("absence",), None),
    (("notice_vs_cure",), None),
    (("numeric",), None),
    (("unit",), None),
    (("derived",), None),
    (("table",), None),
    (("position", "distractor"), None),
    (("conflict", "xref"), "amendment"),
    (("conflict", "table"), "precedence"),
    (("implied_negation", "modality"), None),
    (("stale_xref", "position"), None),
    (("distractor", "numeric"), None),
    (("conflict",), None),
    (("injection",), None),
    (("derived", "unit", "distractor"), None),
    (("absence", "table", "xref"), None),
]
SEEDS = range(1000)


@pytest.mark.parametrize("tags,conflict", COMBOS, ids=["+".join(t) for t, _ in COMBOS])
def test_every_sample_is_valid(
    tags: tuple[str, ...], conflict: ConflictKind | None
) -> None:
    for seed in SEEDS:
        facts = sample_facts(seed, tags, conflict)
        skeleton = sample_skeleton(seed, facts)
        errors = check_facts(facts) + check_skeleton(skeleton, facts)
        assert not errors, (seed, errors)


@pytest.mark.parametrize("tags,conflict", COMBOS[:4])
def test_same_seed_same_sample(
    tags: tuple[str, ...], conflict: ConflictKind | None
) -> None:
    for seed in (0, 42, 999):
        a, b = sample_facts(seed, tags, conflict), sample_facts(seed, tags, conflict)
        assert asdict(a) == asdict(b)
        assert sample_skeleton(seed, a) == sample_skeleton(seed, b)


def test_different_seeds_differ() -> None:
    samples = {repr(asdict(sample_facts(s))) for s in range(50)}
    assert len(samples) == 50


def test_cli_sample_is_deterministic() -> None:
    cmd = [
        sys.executable,
        "-m",
        "corpus.cli",
        "sample",
        "--seed",
        "42",
        "--tags",
        "conflict,xref",
    ]
    first = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    second = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    assert first == second
    assert '"doc_id": "ifm-0042"' in first


def test_unknown_tag_rejected() -> None:
    with pytest.raises(ValueError, match="unknown tags"):
        sample_facts(1, ("entity",))


# ---- tag effects ----


def test_negation_and_implied_negation() -> None:
    assert sample_facts(1, ("negation",)).renewal == "not_auto"
    assert sample_facts(1, ("implied_negation",)).renewal == "mutual"
    assert sample_facts(1).renewal == "auto"


def test_notice_vs_cure_has_breach_notice_and_no_cure() -> None:
    f = sample_facts(3, ("notice_vs_cure",))
    assert f.cure is None and f.breach_notice is not None


def test_unit_tag_uses_years_and_months() -> None:
    f = sample_facts(5, ("unit",))
    assert f.term.unit == "years" and f.convenience_notice.unit == "months"


def test_baseline_is_plain() -> None:
    for seed in range(100):
        f = sample_facts(seed)
        s = sample_skeleton(seed, f)
        assert f.term.style == "digits" and f.margin_in == "clause"
        assert s.numbering == "clause" and s.stale_xref is None


# ---- arithmetic ----


def test_end_of_term_is_the_day_before_the_anniversary() -> None:
    # ifm-0003 (synthetic): effective 9 September 2024, 3 years, ending 8 September 2027
    assert end_of_term(
        date(2024, 9, 9), Duration(3, "years", "words_and_digits")
    ) == date(2027, 9, 8)


def test_end_of_term_clamps_month_end() -> None:
    assert end_of_term(date(2025, 1, 31), Duration(1, "months", "digits")) == date(
        2025, 2, 27
    )


def test_unit_conversions() -> None:
    assert Duration(1, "months", "words").in_days() == 30
    assert Duration(1, "fortnights", "words").in_days() == 14
    assert Duration(2, "years", "digits").in_months() == 24


def test_rate_card_lines_match_hand_computed_values() -> None:
    # Worked by hand from the formulas in src/corpus/ratecard.py. The second row is
    # above the ESI ceiling (flat mediclaim) and the PF wage ceiling; both rows'
    # Sub Total 2 end in .5 and round up.
    card = RateCard(
        Decimal("6.0"),
        (
            Category(
                "Housekeeping Associate", "Unskilled", 40, Decimal(14000), Decimal(700), Decimal(0)
            ),
            Category(
                "Team Leader", "Skilled", 2, Decimal(19000), Decimal(950), Decimal(3000)
            ),
        ),
    )
    expected = {
        # leave wages, bonus, gross, ESI, PF, Sub Total 2, margin, per head
        "Housekeeping Associate": (1083, 1166, 16949, 551, 1820, 19633, 1178, 20811),
        "Team Leader": (1691, 1583, 26224, 1200, 1950, 29687, 1781, 31468),
    }
    for c in card.categories:
        ours = (
            c.leave_wages, c.bonus, c.gross, c.esi, c.pf, c.subtotal2,
            card.margin(c), card.per_head(c),
        )  # fmt: skip
        assert ours == tuple(Decimal(v) for v in expected[c.name]), c.name
    assert check_rate_card(card) == []


# ---- labels ----


@pytest.mark.parametrize(
    "numbering,expected",
    [("clause", "Clause 13"), ("article", "Article 13"), ("roman", "Article XIII")],
)
def test_labels_follow_numbering(numbering: Numbering, expected: str) -> None:
    order = ("definitions",) + tuple(
        c for c in sample_skeleton(0, sample_facts(0)).section_order
    )
    s = Skeleton(numbering, True, True, order, None)
    assert s.label("termination") == expected
    assert s.label("commercials") == "Annexure I"
    assert s.label("amendment") == "Amendment No. 1"


def test_roman() -> None:
    assert [roman(n) for n in (1, 4, 9, 14, 16)] == ["I", "IV", "IX", "XIV", "XVI"]
