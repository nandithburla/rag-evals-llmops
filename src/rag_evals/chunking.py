"""Split Markdown documents into retrievable chunks.

Each "## " section becomes one chunk. Long sections are cut into overlapping word windows,
so a fact near a boundary still appears whole in at least one chunk. Every chunk keeps its
document title and section heading: they are shown to the model and help retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str  # e.g. "pets#1"
    doc_id: str  # file name without .md
    doc_title: str
    section: str
    text: str

    def render(self) -> str:
        """Text used for embedding and keyword search: title + section + body."""
        return f"{self.doc_title} - {self.section}\n{self.text}"


def load_documents(kb_dir: Path) -> list[tuple[str, str]]:
    """(doc_id, markdown) for every .md file except the folder's README."""
    return [
        (path.stem, path.read_text(encoding="utf-8"))
        for path in sorted(Path(kb_dir).glob("*.md"))
        if path.name.lower() != "readme.md"
    ]


def split_document(
    doc_id: str, markdown: str, *, max_words: int = 120, overlap: int = 30
) -> list[Chunk]:
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")

    title = doc_id
    sections: list[tuple[str, list[str]]] = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
        elif stripped.startswith("## "):
            sections.append((stripped[3:].strip(), []))
        elif stripped:
            if not sections:
                sections.append(("Overview", []))
            sections[-1][1].append(stripped)

    chunks: list[Chunk] = []
    for section, lines in sections:
        words = " ".join(lines).split()
        step = max_words - overlap
        start = 0
        while True:
            window = words[start : start + max_words]
            chunks.append(
                Chunk(
                    id=f"{doc_id}#{len(chunks)}",
                    doc_id=doc_id,
                    doc_title=title,
                    section=section,
                    text=" ".join(window),
                )
            )
            if start + max_words >= len(words):
                break
            start += step
    return chunks


def chunk_knowledge_base(kb_dir: Path, **kwargs: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc_id, markdown in load_documents(kb_dir):
        chunks.extend(split_document(doc_id, markdown, **kwargs))
    return chunks
