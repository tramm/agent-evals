"""M8: a deterministic dev/test split, balanced by tag. A cluster stays in one split."""

import random
from collections import Counter

from .plan import PLAN, ROLE_TAGS, Recipe

SPLIT_SEED = 2026
TRIES = 20000


def units(plan: list[Recipe]) -> list[list[Recipe]]:
    """Documents that must travel together: a cluster, or one document alone."""
    clusters: dict[int, list[Recipe]] = {}
    out: list[list[Recipe]] = []
    for r in plan:
        if r.cluster is None:
            out.append([r])
        else:
            clusters.setdefault(r.cluster, []).append(r)
    return out + list(clusters.values())


def capability_tags(r: Recipe) -> set[str]:
    return set(r.tags) - ROLE_TAGS


def imbalance(dev: list[Recipe], test: list[Recipe]) -> int:
    counts_dev = Counter(t for r in dev for t in capability_tags(r))
    counts_test = Counter(t for r in test for t in capability_tags(r))
    total = counts_dev + counts_test
    score = 2 * abs(len(dev) - len(test))
    for tag, n in total.items():
        score += abs(counts_dev[tag] - counts_test[tag])
        if n >= 2 and not (counts_dev[tag] and counts_test[tag]):
            score += 100  # a tag with two documents must appear on both sides
    return score


def assign(plan: list[Recipe] = PLAN) -> dict[str, str]:
    """Best of a fixed, seeded random search: the same plan always gives the same split."""
    rng = random.Random(SPLIT_SEED)
    groups = units(plan)
    best: dict[str, str] = {}
    best_score: int | None = None
    for _ in range(TRIES):
        picks = [rng.random() < 0.5 for _ in groups]
        dev = [r for g, p in zip(groups, picks, strict=True) if p for r in g]
        test = [r for g, p in zip(groups, picks, strict=True) if not p for r in g]
        score = imbalance(dev, test)
        if best_score is None or score < best_score:
            best_score = score
            best = {r.doc_id: "dev" for r in dev} | {r.doc_id: "test" for r in test}
    return best


SPLITS = assign()
