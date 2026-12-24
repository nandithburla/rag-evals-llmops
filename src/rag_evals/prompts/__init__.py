"""Versioned prompts. Each version is a YAML file, so a prompt change is a reviewed diff
and the eval report can compare versions side by side."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROMPTS_DIR = Path(__file__).parent


@dataclass(frozen=True)
class Prompt:
    version: str
    description: str
    system: str
    user: str

    def render(self, *, question: str, context: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system.strip()},
            {"role": "user", "content": self.user.format(question=question, context=context)},
        ]


def available_versions() -> list[str]:
    return sorted(p.stem for p in PROMPTS_DIR.glob("*.yaml"))


def load_prompt(version: str) -> Prompt:
    path = PROMPTS_DIR / f"{version}.yaml"
    if not path.exists():
        raise ValueError(f"Unknown prompt version {version!r}. Available: {available_versions()}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Prompt(
        version=data["version"],
        description=data.get("description", ""),
        system=data["system"],
        user=data["user"],
    )
