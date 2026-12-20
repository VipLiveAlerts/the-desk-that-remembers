"""Token estimation.

One counter, used for BOTH the context-stuffing baseline and engineered
retrieval, so the benchmark comparison is apples-to-apples. It is an
approximation (chars/4, the standard rough heuristic for English text),
documented as such everywhere the numbers are reported. Swap in a real
tokenizer here and every metric in the repo follows.
"""

from __future__ import annotations


def approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)
