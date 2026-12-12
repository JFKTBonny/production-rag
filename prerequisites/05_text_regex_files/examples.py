"""Runnable tour of text processing, regex, pathlib and hashing.

python prerequisites/05_text_regex_files/examples.py
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unicodedata
from pathlib import Path

# --- strings ---------------------------------------------------------------------
raw = "  Refund\u00a0Policy  \r\n\r\n\r\n\r\nBody text.\r\n"
print(repr(raw.split(" ")))  # the NBSP is NOT split on
clean = raw.replace("\r\n", "\n").replace("\u00a0", " ")
clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
print(repr(clean))

composed, decomposed = "caf\u00e9", "cafe\u0301"
print("look equal, are equal?", composed == decomposed)
print(
    "after NFC:", unicodedata.normalize("NFC", composed) == unicodedata.normalize("NFC", decomposed)
)

# --- regex: findall, groups, finditer -------------------------------------------------
CITATION_RE = re.compile(r"\[(\d{1,3})\]")
answer = "Refunds take 5-10 days [2]. Bank transfers take longer [2][3]."
print("findall:", CITATION_RE.findall(answer))
for m in CITATION_RE.finditer(answer):
    print(f"  {m.group(0)} -> number {m.group(1)} at {m.start()}..{m.end()}")

# --- regex: anchors, groups, match vs search ----------------------------------------
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
for line in ["## Annual plans  ", "#hashtag", "text ## not a heading"]:
    m = HEADING_RE.match(line)
    print(f"  {line!r:28} ->", (len(m.group(1)), m.group(2)) if m else None)

# --- regex: sub with a function -------------------------------------------------------------


def keep_valid(m: re.Match[str]) -> str:
    return m.group(0) if 1 <= int(m.group(1)) <= 2 else ""


print("validated:", CITATION_RE.sub(keep_valid, "A [1]. B [7]. C [2]."))

# --- greedy vs lazy ----------------------------------------------------------------------
print("greedy:", re.findall(r"<.+>", "<a> <b>"), "| lazy:", re.findall(r"<.+?>", "<a> <b>"))

# --- lookahead ---------------------------------------------------------------------------------
# Split after ". " but not inside "3.14": the period must be FOLLOWED by whitespace.
print(re.split(r"(?<=\.)\s+", "Pi is 3.14 roughly. Next sentence. End"))

# --- pathlib + hashing + JSON lines -------------------------------------------------------
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "docs" / ".hidden").mkdir(parents=True)
    (root / "docs" / "a.md").write_text("# A\nalpha", encoding="utf-8")
    (root / "docs" / "b.txt").write_text("beta", encoding="utf-8")
    (root / "docs" / ".hidden" / "secret.md").write_text("x", encoding="utf-8")

    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root)
            digest = hashlib.sha256(p.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            print(f"  {rel.as_posix():22} suffix={p.suffix:5} sha256={digest[:12]}…")

    jsonl = root / "golden.jsonl"
    rows = [{"id": "q1", "question": "Refund window?"}, {"id": "q2", "question": "E-4012?"}]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print("jsonl round-trip:", [json.loads(line) for line in jsonl.read_text().splitlines()])

print(
    "built-in hash() changes per process; sha256 never does:",
    hashlib.sha256(b"same").hexdigest()[:12],
)
