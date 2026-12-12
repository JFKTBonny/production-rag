"""Token counting for chunk budgets.

Why tokens and not characters? Embedding models and LLMs have limits measured
in tokens, and the characters-per-token ratio varies a lot (English prose ~4,
code ~3, CJK text ~1). A character budget that is safe for prose silently
overflows for code, and the overflow is *truncated* by the embedding model -
the end of the chunk simply never makes it into the vector.

We use tiktoken's cl100k_base as a stable, fast yardstick. It is not the exact
tokenizer of every embedding model, so keep a safety margin (see
``chunk_size_tokens`` in config.py). If tiktoken is unavailable (offline CI,
minimal installs) we fall back to a conservative estimate.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

log = logging.getLogger(__name__)

TokenCounter = Callable[[str], int]


def approx_token_count(text: str) -> int:
    """~4 characters per token: deliberately a slight over-estimate for prose."""
    return math.ceil(len(text) / 4) if text else 0


def default_token_counter() -> TokenCounter:
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
    except Exception as exc:  # network-less first run, missing package, ...
        log.warning("tiktoken unavailable (%s); using approximate token counts", exc)
        return approx_token_count

    def count(text: str) -> int:
        return len(enc.encode(text, disallowed_special=()))

    return count
