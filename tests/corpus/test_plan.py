from collections import Counter
from dataclasses import replace
from datetime import timedelta

from corpus.export import recipe
from corpus.facts import check_facts, sample_cluster
from corpus.plan import ALLOCATION, PLAN, Recipe, allocation_row, materialize, recipe_of


def test_cluster_shares_parties_and_follows_on() -> None:
    original, renewal, amended = sample_cluster(300)
    assert original.parties == renewal.parties == amended.parties
    assert original.end_date and renewal.effective_date
    assert renewal.effective_date == original.end_date + timedelta(days=1)
    assert renewal.signing_date < renewal.effective_date
    assert [f.doc_id for f in (original, renewal, amended)] == [
        "ifm-0300",
        "ifm-0301",
        "ifm-0302",
    ]
    for f in (original, renewal, amended):
        assert check_facts(f) == [], f.doc_id


def test_amended_is_the_renewal_plus_amendment() -> None:
    _, renewal, amended = sample_cluster(300)
    assert renewal.amendment is None and amended.amendment is not None
    same = replace(amended, doc_id=renewal.doc_id, tags=renewal.tags, amendment=None)
    assert same == renewal
    assert renewal.effective_date is not None
    assert amended.amendment.dated > renewal.effective_date


def test_amended_shares_the_renewal_layout() -> None:
    _, renewal_recipe, amended_recipe = (recipe_of(f) for f in sample_cluster(300))
    assert materialize(renewal_recipe)[1] == materialize(amended_recipe)[1]


def test_recipes_round_trip_through_the_manifest() -> None:
    for r in PLAN:
        facts, _ = materialize(r)
        entry: dict[str, object] = recipe(facts)
        assert Recipe.from_manifest(entry) == r, r.doc_id


def test_plan_is_valid_and_unique() -> None:
    ids = [r.doc_id for r in PLAN]
    assert len(ids) == len(set(ids))
    for r in PLAN:
        materialize(r)  # raises InvalidSample on any constraint violation


def test_plan_meets_the_allocation() -> None:
    rows = Counter(allocation_row(r.tags) for r in PLAN)
    assert rows["other"] == 0
    for row, target in ALLOCATION.items():
        assert rows[row] == target, row
