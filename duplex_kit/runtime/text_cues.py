"""Incremental ASR text diff helper."""

from __future__ import annotations


def extract_new_segment(prev_text: str, cur_text: str) -> str:
    """Return the newly added suffix between two incremental ASR snapshots."""
    prev = (prev_text or "").strip()
    cur = (cur_text or "").strip()
    if not prev:
        return cur
    if cur.startswith(prev):
        return cur[len(prev) :].strip()
    n = min(len(prev), len(cur))
    i = 0
    while i < n and prev[i] == cur[i]:
        i += 1
    return cur[i:].strip()
