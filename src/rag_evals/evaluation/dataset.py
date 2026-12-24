"""The golden set: questions with known answers and the documents that contain them."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

QUESTION_TYPES = ("single", "multi", "unanswerable")


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    reference_answer: str
    source_docs: tuple[str, ...]
    type: str

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


def load_golden_set(path: Path) -> list[GoldenItem]:
    items = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        item = GoldenItem(
            id=row["id"],
            question=row["question"],
            reference_answer=row["reference_answer"],
            source_docs=tuple(row["source_docs"]),
            type=row["type"],
        )
        if item.type not in QUESTION_TYPES:
            raise ValueError(f"line {line_no}: unknown type {item.type!r}")
        if item.answerable != bool(item.source_docs):
            raise ValueError(f"line {line_no}: answerable questions need source_docs, others none")
        items.append(item)
    return items
