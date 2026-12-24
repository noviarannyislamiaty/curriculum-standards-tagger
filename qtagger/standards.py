"""Load and validate the learning-objective framework."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CODE_RE = re.compile(r"^[MS](?:6|7|8|9)\.[A-Z]{1,3}\.\d+$")


@dataclass(frozen=True)
class Objective:
    code: str
    grade: int
    subject: str
    domain: str
    title: str
    description: str
    keywords: tuple[str, ...] = field(default_factory=tuple)

    @property
    def document(self) -> str:
        """Text used for retrieval: title + description + keywords."""
        return f"{self.title}. {self.description} " + " ".join(self.keywords)


class Framework:
    def __init__(self, objectives: list[Objective], name: str = "", version: str = ""):
        self.objectives = objectives
        self.name = name
        self.version = version
        self._by_code = {o.code: o for o in objectives}
        validate(objectives)

    @classmethod
    def load(cls, path: str | Path) -> "Framework":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        objs = [Objective(code=o["code"], grade=int(o["grade"]), subject=o["subject"], domain=o["domain"],
                          title=o["title"], description=o["description"], keywords=tuple(o.get("keywords", [])))
                for o in raw["objectives"]]
        return cls(objs, raw.get("framework", ""), raw.get("version", ""))

    @property
    def codes(self) -> list[str]:
        return [o.code for o in self.objectives]

    def get(self, code: str) -> Objective:
        return self._by_code[code]

    def __contains__(self, code: str) -> bool:
        return code in self._by_code

    def __len__(self) -> int:
        return len(self.objectives)


def validate(objectives: list[Objective]) -> None:
    codes = [o.code for o in objectives]
    if len(set(codes)) != len(codes):
        raise ValueError("duplicate objective codes")
    for o in objectives:
        if not CODE_RE.match(o.code):
            raise ValueError(f"bad code format: {o.code}")
        if int(o.code[1]) != o.grade:
            raise ValueError(f"grade mismatch in {o.code}")
        if (o.code[0] == "M") != (o.subject == "Math"):
            raise ValueError(f"subject mismatch in {o.code}")
        if not o.description or not o.keywords:
            raise ValueError(f"missing description/keywords in {o.code}")


def normalize_legacy_tag(tag: str, framework: Framework) -> str | None:
    """Try to map a messy legacy tag to a valid code; return None if impossible."""
    if tag is None:
        return None
    t = str(tag).strip()
    if not t or t.lower() == "nan":
        return None
    up = t.upper()
    if up in framework:
        return up
    return None
