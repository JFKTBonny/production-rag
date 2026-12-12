# 05 · Text processing, regular expressions, files and hashing

**Time:** 2 hours · **Needed for:** `ingestion/` (all of it), `generation/citations.py`, `store/postgres.py`, `eval/`

RAG is text processing at scale. Before any AI model is involved, the repo has to read
files, clean text, find headings, split sentences, parse `[3]`-style citations and hash
content. All of that is plain Python string handling and regular expressions.

---

## 1. Strings: the essentials

```python
s = "  Refund Policy\r\n"
s.strip()  # "Refund Policy"         (also lstrip/rstrip)
s.lower(), s.upper()
"a,b,,c".split(",")  # ['a', 'b', '', 'c']
"a  b\n c".split()  # ['a', 'b', 'c']  <- no argument: split on any whitespace run
" > ".join(["Doc", "Section"])  # "Doc > Section"
"INV-2024".startswith("INV-")
text.replace("\r\n", "\n")
f"{name!r} has {n:,} chunks, score={score:.3f}"  # f-string formatting
```

Strings are **immutable**. Every method returns a new string. Building a large string with
`+=` in a loop copies it repeatedly; collect the parts in a list and `"".join(parts)` once.

### Unicode traps that break search

- `"\u00a0"` (a non-breaking space, common in HTML and PDFs) looks like a space but isn't one. Keyword search will fail to match across it. The loader replaces it.
- `"é"` can be stored as one code point or two (`e` plus a combining accent). Use `unicodedata.normalize("NFC", s)` when comparing text from different sources.
- `len()` counts code points, not bytes and not tokens (see `ingestion/tokens.py`).

## 2. Regular expressions with `re`

A regex is a small pattern language for finding text. Always use **raw strings** (`r"..."`)
so backslashes reach the regex engine unchanged.

| Pattern | Matches |
|---|---|
| `\d` `\w` `\s` | digit · word character (letter, digit, `_`) · whitespace |
| `.` | any character except newline (any character at all with `re.DOTALL`) |
| `[abc]` `[^abc]` | one of · none of |
| `*` `+` `?` `{2,5}` | 0+ · 1+ · 0 or 1 · 2 to 5 repetitions |
| `*?` `+?` | **lazy**: as few as possible |
| `^` `$` | start · end (of each line with `re.MULTILINE`) |
| `( )` | capture group → `m.group(1)` |
| `(?: )` | group without capturing |
| `(?=...)` | lookahead: "followed by", without consuming the text |
| `\[` `\.` | a literal `[` or `.` (escape special characters) |

```python
import re

CITATION_RE = re.compile(r"\[(\d{1,3})\]")  # compile once at module level, reuse

CITATION_RE.findall("A [1]. B [12][3].")  # ['1', '12', '3']   (the group contents)
for m in CITATION_RE.finditer(text):  # Match objects with positions
    m.group(0), m.group(1), m.start(), m.end()

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
m = HEADING_RE.match("## Annual plans ")  # match() anchors at the start
m.group(1), m.group(2)  # ('##', 'Annual plans')

re.sub(r"\n{3,}", "\n\n", text)  # collapse runs of blank lines
```

### `re.sub` with a function

`re.sub` can call a function for every match and use its return value as the replacement.
`generation/citations.py` uses this to validate each citation and remove invalid ones in
a single pass:

```python
def replace(m: re.Match) -> str:
    n = int(m.group(1))
    return m.group(0) if 1 <= n <= num_sources else ""  # keep valid, drop invalid


CITATION_RE.sub(replace, "Claim [1]. Made up [9].")  # 'Claim [1]. Made up .'
```

### Greedy vs lazy

```python
re.findall(r"<.+>", "<a> <b>")  # ['<a> <b>']    greedy: as much as possible
re.findall(r"<.+?>", "<a> <b>")  # ['<a>', '<b>'] lazy: as little as possible
```

The repo's sentence splitter, `.+?(?:[.!?](?=\s)|$)\s*`, combines several of these ideas:
lazily take characters up to a sentence-ending punctuation mark that's followed by
whitespace (lookahead), or up to the end of the text, then take the trailing whitespace too.
Because every character belongs to exactly one match, `"".join(sentences) == text`.
You'll write a version of it in the exercises.

**Debug regexes interactively** at [regex101.com](https://regex101.com) (choose the
Python flavour). Paste the pattern and some sample text, and it explains each part.

## 3. Files with `pathlib`

```python
from pathlib import Path

root = Path("data/sample")
path = root / "refund-policy.md"  # the / operator joins paths, on every OS
path.exists(), path.is_file(), path.is_dir()
path.name, path.stem, path.suffix  # 'refund-policy.md', 'refund-policy', '.md'
path.parent  # Path('data/sample')
text = path.read_text(encoding="utf-8")  # ALWAYS pass the encoding explicitly
path.write_text(text, encoding="utf-8")

sorted(root.rglob("*.md"))  # recursive search; sort for a stable order
path.resolve()  # absolute path, with symlinks and '..' resolved
path.relative_to(root)  # Path('refund-policy.md')
path.as_posix()  # forward slashes, even on Windows: use for ids
```

`encoding="utf-8"` matters: without it, Python uses the platform default, which on some
Windows set-ups isn't UTF-8. The same file then reads differently on different machines.
`errors="replace"` turns undecodable bytes into `�` instead of crashing.

## 4. Hashing with `hashlib`

A cryptographic hash maps any text to a fixed-length fingerprint. The same input always
gives the same output, and different inputs effectively never collide.

```python
import hashlib

hashlib.sha256("hello".encode("utf-8")).hexdigest()  # 64 hex characters
```

The repo uses hashes for **change detection** (has this document changed since the last
ingestion?) and **stable ids** (the same chunk gets the same id on every run). Hash
functions work on bytes, so encode strings first, always as UTF-8.

`hash("x")` (the built-in) is **not** suitable: it's randomised per process for security
reasons, so it differs between runs.

## 5. JSON and JSON Lines

```python
import json

json.loads('{"a": 1}')  # str -> dict
json.dumps(obj, indent=2, ensure_ascii=False, default=str)  # dict -> str
```

**JSON Lines** (`.jsonl`) stores one JSON object per line. It's ideal for datasets such as
`eval/golden.jsonl`: you can append to it, stream it, and diffs are readable line by line.

---

## Exercises

```bash
python prerequisites/05_text_regex_files/examples.py
python prerequisites/05_text_regex_files/exercises.py
```

You'll implement simplified versions of the repo's citation parser, heading parser,
sentence splitter, content hash, and file discovery.

## ✅ Check yourself

1. Why compile regexes at module level?
2. What does `(?=\s)` match, and why doesn't it consume the whitespace?
3. Why use `as_posix()` when building document ids?
4. Why not use the built-in `hash()` for content hashes?

<details><summary>Answers</summary>

1. To compile the pattern once and reuse it, and to give it a descriptive name. (Python caches recent patterns anyway; the gain is mostly readability.)
2. A position that is followed by whitespace. Lookarounds assert what comes next without making it part of the match.
3. So ids are identical on Windows and on Linux.
4. It's randomised per process, so the value changes between runs.
</details>

**Further reading:** [Regex HOWTO](https://docs.python.org/3/howto/regex.html) ·
[pathlib](https://docs.python.org/3/library/pathlib.html) ·
[hashlib](https://docs.python.org/3/library/hashlib.html)
