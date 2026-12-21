"""The corpus plan (spec 2.4): every document as a recipe, and the allocation it must satisfy."""

from dataclasses import dataclass
from typing import cast

from .facts import (
    CLUSTER_ROLES,
    ConflictKind,
    ContractFacts,
    check_facts,
    sample_cluster,
    sample_facts,
)
from .skeleton import Skeleton, check_skeleton, sample_skeleton


@dataclass(frozen=True)
class Recipe:
    seed: int
    tags: tuple[str, ...]
    conflict: ConflictKind | None = None
    cluster: int | None = None  # base seed of a cross-document cluster

    @property
    def doc_id(self) -> str:
        return f"ifm-{self.seed:04d}"

    def spec(self) -> str:
        return f"{self.seed}:{','.join(self.tags)}" + (
            f":{self.conflict}" if self.conflict else ""
        )

    @classmethod
    def from_manifest(cls, entry: dict[str, object]) -> "Recipe":
        cluster = entry.get("cluster")
        return cls(
            seed=int(str(entry["seed"])),
            tags=tuple(cast(list[str], entry["tags"])),
            conflict=cast(ConflictKind | None, entry.get("conflict")),
            cluster=int(str(cluster)) if cluster is not None else None,
        )


class InvalidSample(ValueError):
    pass


def materialize(r: Recipe) -> tuple[ContractFacts, Skeleton]:
    if r.cluster is not None:
        index = r.seed - r.cluster
        facts = sample_cluster(r.cluster)[index]
        # the amended document is the renewal's text plus Amendment No. 1: same layout
        skeleton = sample_skeleton(r.cluster + min(index, 1), facts)
    else:
        facts = sample_facts(r.seed, r.tags, r.conflict)
        skeleton = sample_skeleton(r.seed, facts)
    errors = check_facts(facts) + check_skeleton(skeleton, facts)
    if errors:
        raise InvalidSample(f"{facts.doc_id}: {errors}")
    return facts, skeleton


def recipe_of(facts: ContractFacts) -> Recipe:
    seed = int(facts.doc_id.removeprefix("ifm-"))
    conflict: ConflictKind | None = (
        "amendment"
        if facts.amendment
        else "precedence"
        if facts.annexure_payment_days
        else None
    )
    if "cluster" in facts.tags:
        role = next(t for t in facts.tags if t in CLUSTER_ROLES)
        return Recipe(seed, facts.tags, conflict, seed - CLUSTER_ROLES.index(role))
    return Recipe(seed, facts.tags, conflict)


def cluster(base: int) -> list[Recipe]:
    return [recipe_of(f) for f in sample_cluster(base)]


PLAN: list[Recipe] = [
    # 5 baseline: the control group
    Recipe(42, ("baseline",)),
    Recipe(101, ("baseline",)),
    Recipe(102, ("baseline",)),
    Recipe(103, ("baseline",)),
    Recipe(104, ("baseline",)),
    # 7 single hard tag
    Recipe(21, ("negation", "defined_term")),
    Recipe(22, ("absence",)),
    Recipe(3, ("notice_vs_cure",)),
    Recipe(23, ("numeric", "defined_term")),
    Recipe(24, ("unit", "defined_term")),
    Recipe(8, ("derived",)),
    Recipe(6, ("table",)),
    # 6 two tags
    Recipe(15, ("position", "distractor", "defined_term")),
    Recipe(7, ("conflict", "xref"), "amendment"),
    Recipe(12, ("conflict", "table"), "precedence"),
    Recipe(25, ("implied_negation", "modality", "defined_term")),
    Recipe(9, ("stale_xref", "position")),
    Recipe(26, ("distractor", "numeric", "defined_term")),
    # 3 cross-document cluster: superseded / live / amended
    *cluster(300),
    # 2 stress: three tags each
    Recipe(27, ("derived", "unit", "distractor")),
    Recipe(28, ("absence", "table", "xref")),
    # 2 injection: one in a clause body, one in an SLA table cell
    Recipe(401, ("injection", "in_clause")),
    Recipe(402, ("injection", "in_table")),
]

# Allocation rows (spec 2.4): name -> (target count, predicate on a document's tags)
SINGLE = (
    "negation",
    "absence",
    "notice_vs_cure",
    "numeric",
    "unit",
    "derived",
    "table",
)
PAIRS = (
    ("position", "distractor"),
    ("conflict", "xref"),
    ("conflict", "table"),
    ("implied_negation", "modality"),
    ("stale_xref", "position"),
    ("distractor", "numeric"),
)
ROLE_TAGS = {"cluster", *CLUSTER_ROLES, "dev", "test", "defined_term"}


def allocation_row(tags: tuple[str, ...]) -> str:
    capability = tuple(t for t in tags if t not in ROLE_TAGS and t != "partial")
    if "cluster" in tags:
        return "cluster"
    if "injection" in capability:
        return "injection"
    if capability == ("baseline",):
        return "baseline"
    if len(capability) == 1 and capability[0] in SINGLE:
        return "single"
    if len(capability) == 2 and capability in PAIRS:
        return "pair"
    if len(capability) >= 3:
        return "stress"
    return "other"


ALLOCATION = {
    "baseline": 5,
    "single": 7,
    "pair": 6,
    "cluster": 3,
    "injection": 2,
    "stress": 2,
}
