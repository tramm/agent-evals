from collections import Counter

from corpus.export import SYNTHETIC_DIR
from corpus.plan import PLAN, ROLE_TAGS
from corpus.split import SPLITS, assign
from evals.cases import load_cases
from evals.run import RunRecord, report


def test_every_document_has_a_split_and_sizes_are_close() -> None:
    assert set(SPLITS) == {r.doc_id for r in PLAN}
    sizes = Counter(SPLITS.values())
    assert abs(sizes["dev"] - sizes["test"]) <= 1


def test_split_is_deterministic() -> None:
    assert assign() == SPLITS


def test_cluster_stays_on_one_side() -> None:
    sides = {SPLITS[r.doc_id] for r in PLAN if r.cluster is not None}
    assert len(sides) == 1


def test_tags_on_two_documents_appear_on_both_sides() -> None:
    sides: dict[str, set[str]] = {}
    counts: Counter[str] = Counter()
    for r in PLAN:
        for tag in set(r.tags) - ROLE_TAGS:
            counts[tag] += 1
            sides.setdefault(tag, set()).add(SPLITS[r.doc_id])
    for tag, n in counts.items():
        if n >= 2 and tag not in ("in_clause", "in_table"):
            assert sides[tag] == {"dev", "test"}, tag


def test_golden_file_is_complete_and_scores_one() -> None:
    cases = load_cases(SYNTHETIC_DIR / "golden.jsonl")
    assert len(cases) == 25
    for case in cases:
        assert SPLITS[case.id] in case.tags
        r = report([case], [RunRecord(case.id, 1, "ref", case.expected, 0.0)])
        assert r.accuracy == 1.0, case.id
