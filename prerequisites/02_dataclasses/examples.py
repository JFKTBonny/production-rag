"""Runnable tour of dataclasses.

python prerequisites/02_dataclasses/examples.py
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, dataclass, field, replace

# --- generated __init__, __repr__, __eq__ -------------------------------------


@dataclass
class Citation:
    number: int
    source: str
    snippet: str = ""


a = Citation(1, "refunds.md")
b = Citation(1, "refunds.md")
print(a)  # Citation(number=1, source='refunds.md', snippet='')
print("equal by value:", a == b, "| same object:", a is b)

# --- the mutable default problem, shown without dataclasses --------------------


def append_bad(item, bucket=[]):
    bucket.append(item)
    return bucket


print("shared default:", append_bad(1), append_bad(2))  # [1, 2] [1, 2]  <- surprise!


@dataclass
class Scored:
    id: str
    scores: dict[str, float] = field(default_factory=dict)


x, y = Scored("x"), Scored("y")
x.scores["vector"] = 0.9
print("independent dicts:", x.scores, y.scores)

# --- frozen + replace ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Chunk:
    source: str
    index: int
    text: str
    heading_path: tuple[str, ...] = ()

    @property
    def header(self) -> str:
        return " > ".join(self.heading_path)

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("index must be >= 0")


c = Chunk("refunds.md", 0, "Refunds within 14 days.", ("Refunds", "Annual"))
print(c.header)
try:
    c.text = "changed"  # type: ignore[misc]
except FrozenInstanceError as exc:
    print("frozen:", type(exc).__name__)

c2 = replace(c, text="Refunds within 30 days.")
print("original kept:", c.text, "| copy:", c2.text)

try:
    Chunk("x.md", -1, "bad")
except ValueError as exc:
    print("__post_init__ validation:", exc)

print("asdict:", asdict(c))

# --- slots stop typos ---------------------------------------------------------------
try:
    c.txet = "oops"  # type: ignore[attr-defined]
except (AttributeError, FrozenInstanceError, TypeError) as exc:
    print("typo caught:", type(exc).__name__)
