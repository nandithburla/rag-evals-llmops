"""Quality gate: compare eval scores with thresholds; any failure fails the CI job."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class GateResult:
    metric: str
    value: float | None
    rule: str  # "min" or "max"
    threshold: float
    passed: bool


def load_thresholds(path: Path, section: str) -> dict[str, dict[str, float]]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return data.get(section, {})


def check_gate(
    summary: dict[str, Any], thresholds: dict[str, dict[str, float]]
) -> list[GateResult]:
    results = []
    for metric, rules in thresholds.items():
        value = summary.get(metric)
        for rule, threshold in rules.items():
            if rule not in ("min", "max"):
                raise ValueError(f"{metric}: rule must be 'min' or 'max', got {rule!r}")
            if value is None:
                passed = False  # a metric that could not be computed never passes silently
            elif rule == "min":
                passed = value >= threshold
            else:
                passed = value <= threshold
            results.append(GateResult(metric, value, rule, threshold, passed))
    return results
