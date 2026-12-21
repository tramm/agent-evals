"""The contract tools every agentic system gets: identical behaviour across frameworks.

One ContractTools per question run; it records every section the agent saw and how many
times each tool was called (the same count in every framework, since the code is shared).
"""

import threading
from collections import Counter
from collections.abc import Callable
from typing import Annotated, Any

from pydantic import Field

from .retrieval import BM25, Chunk, chunk_corpus, directory, section_texts
from .schema import Evidence

SEARCH_K = 5


def show(chunks: list[Chunk]) -> str:
    return "\n\n".join(c.show() for c in chunks)


class ContractIndex:
    """Built once per corpus, shared by every run."""

    def __init__(self, corpus: dict[str, str]) -> None:
        self.index = BM25(chunk_corpus(corpus))
        self.sections = {i: dict(section_texts(md)) for i, md in corpus.items()}
        self.listing = directory(corpus)


class ContractTools:
    def __init__(self, index: ContractIndex) -> None:
        self.index = index
        self.seen: list[Evidence] = []
        self.calls: Counter[str] = Counter()
        self._lock = threading.Lock()

    def functions(self, field_descriptions: bool = True) -> list[Callable[..., Any]]:
        """Plain functions with typed, described parameters, for any framework to wrap.

        Parameter descriptions are pydantic Fields by default (tether runtime, LangChain);
        Strands accepts only plain-string descriptions, so it passes False. Same text either way.
        """
        index, seen, lock, calls = self.index, self.seen, self._lock, self.calls

        def described(text: str) -> object:
            return Field(description=text) if field_descriptions else text

        def list_contracts() -> str:
            """List every contract in the collection: document id, Client, Service Provider, place and date made."""
            with lock:
                calls["list_contracts"] += 1
            return index.listing

        def search_contracts(
            query: Annotated[
                str, described("keywords, e.g. party names and the term sought")
            ],
        ) -> str:
            """Search all contracts; returns the best-matching passages with document id and section label."""
            hits = index.index.search(query, SEARCH_K)
            with lock:
                calls["search_contracts"] += 1
                seen.extend(Evidence(doc_id=c.doc_id, section=c.section) for c in hits)
            return show(hits) or "no matches"

        def read_section(
            doc_id: Annotated[str, described("document id, e.g. ifm-0007")],
            section: Annotated[
                str,
                described(
                    'section label, e.g. "Clause 4", "Article IV", "Annexure I", "Preamble"'
                ),
            ],
        ) -> str:
            """Read one whole section of one contract."""
            with lock:
                calls["read_section"] += 1  # bad labels included: the call was made
            text = index.sections.get(doc_id, {}).get(section)
            if text is None:
                known = (
                    ", ".join(index.sections.get(doc_id, {}))
                    or "none: unknown document id"
                )
                return f"No section {section!r} in {doc_id}. Sections: {known}"
            with lock:
                seen.append(Evidence(doc_id=doc_id, section=section))
            return text

        return [list_contracts, search_contracts, read_section]
