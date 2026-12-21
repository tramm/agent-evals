"""System-side document handling: section chunks, a contract directory, BM25 search.

This is part of the system under test, so it reads only the rendered markdown.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..cases import load_cases

HEADING_LABELS = (
    (re.compile(r"^(\d+)\. "), "Clause {}"),
    (re.compile(r"^ARTICLE (\d+) – "), "Article {}"),
    (re.compile(r"^ARTICLE ([IVXL]+) – "), "Article {}"),
    (re.compile(r"^ANNEXURE ([IVX]+) – "), "Annexure {}"),
    (re.compile(r"^AMENDMENT NO\. (\d+)"), "Amendment No. {}"),
)
PREAMBLE = "Preamble"
WINDOW = 2000  # characters per chunk for long sections
OVERLAP = 200
TOKEN = re.compile(r"[a-z0-9]+")


def label_of(heading: str) -> str | None:
    for pattern, template in HEADING_LABELS:
        if m := pattern.match(heading):
            return template.format(m.group(1))
    return None


def load_corpus(golden: Path) -> dict[str, str]:
    """doc_id -> rendered markdown, for every case in a golden file."""
    return {c.id: c.fixture.read_text(encoding="utf-8") for c in load_cases(golden)}


def section_texts(markdown: str) -> list[tuple[str, str]]:
    """(label, text) in document order; text before the first numbered heading is the Preamble."""
    out: list[tuple[str, list[str]]] = [(PREAMBLE, [])]
    for line in markdown.splitlines():
        label = label_of(line[3:].strip()) if line.startswith("## ") else None
        if label:
            out.append((label, [line]))
        else:
            out[-1][1].append(line)
    return [
        (label, "\n".join(lines).strip())
        for label, lines in out
        if "".join(lines).strip()
    ]


@dataclass(frozen=True)
class Party:
    doc_id: str
    client: str
    provider: str
    made: str  # "made at Mumbai on this 8 March 2025"


CLIENT = re.compile(r"^(.+?), a company incorporated", re.MULTILINE)
PROVIDER = re.compile(r"^M/s\. (.+?), hereinafter", re.MULTILINE)
MADE = re.compile(r"is made at (.+?)$", re.MULTILINE)


def parties(doc_id: str, markdown: str) -> Party:
    def find(pattern: re.Pattern[str]) -> str:
        m = pattern.search(markdown)
        return m.group(1).strip() if m else "unknown"

    return Party(doc_id, find(CLIENT), find(PROVIDER), find(MADE))


def directory(corpus: dict[str, str]) -> str:
    rows = [parties(i, md) for i, md in sorted(corpus.items())]
    return "\n".join(
        f"- {p.doc_id}: {p.client} with {p.provider} (made at {p.made})" for p in rows
    )


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    section: str
    text: str
    header: str  # the document's parties, prefixed for indexing and display

    def show(self) -> str:
        return f"[{self.doc_id} | {self.section}] ({self.header})\n{self.text}"


def chunk_corpus(corpus: dict[str, str]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc_id, markdown in sorted(corpus.items()):
        p = parties(doc_id, markdown)
        header = f"{p.client} with {p.provider}"
        for label, text in section_texts(markdown):
            start = 0
            while True:
                chunks.append(
                    Chunk(doc_id, label, text[start : start + WINDOW], header)
                )
                if start + WINDOW >= len(text):
                    break
                start += WINDOW - OVERLAP
    return chunks


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [
            Counter(tokens(f"{c.header} {c.section} {c.text}")) for c in chunks
        ]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.lengths)
        df: Counter[str] = Counter(t for d in self.docs for t in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int) -> list[Chunk]:
        terms = set(tokens(query))
        scores: list[tuple[float, int]] = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in terms:
                if t in d:
                    tf = d[t]
                    norm = tf + self.k1 * (
                        1 - self.b + self.b * self.lengths[i] / self.avg
                    )
                    s += self.idf[t] * tf * (self.k1 + 1) / norm
            scores.append((s, i))
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [self.chunks[i] for s, i in scores[:k] if s > 0]
