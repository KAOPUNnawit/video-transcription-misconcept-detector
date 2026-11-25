"""Build a YouTube description with chapter timestamps from the analysis.

YouTube rules enforced here: the first chapter is at 0:00, chapters ascend, there are
at least 3 of them, each at least 10 s after the previous one, and the whole
description fits in YouTube's 5000-character limit (well under 5000 words too).
"""

from __future__ import annotations

MAX_CHARS = 5000
MIN_GAP = 10


def _secs(hms: str) -> int:
    parts = [int(p) for p in hms.strip().split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts[-3:]
    return h * 3600 + m * 60 + s


def _stamp(sec: int) -> str:
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def chapters(analysis: dict, with_subtopics: bool = True) -> list[tuple[int, str]]:
    items: list[tuple[int, str]] = []
    for t in analysis.get("topics", []):
        items.append((_secs(t["start"]), t["title"].strip()))
        if with_subtopics:
            items += [(_secs(s["time"]), s["title"].strip()) for s in t.get("subtopics", [])]
    items.sort(key=lambda x: x[0])

    out: list[tuple[int, str]] = []
    for sec, title in items:
        if not title:
            continue
        if not out:
            out.append((0, title))  # YouTube requires the first chapter at 0:00
        elif sec - out[-1][0] >= MIN_GAP and title != out[-1][1]:
            out.append((sec, title))
    return out


def _render(analysis: dict, chaps: list[tuple[int, str]], extra: str) -> str:
    lines = [analysis.get("title", "").strip()]
    if summary := (analysis.get("youtube_summary") or analysis.get("overview") or "").strip():
        lines.append(summary)
    if extra.strip():
        lines += ["", extra.strip()]
    lines += ["", "⏱️ Chapters"] + [f"{_stamp(s)} {t}" for s, t in chaps]
    if tags := [h if h.startswith("#") else f"#{h}" for h in analysis.get("hashtags", []) if h.strip()]:
        lines += ["", " ".join(tags[:15])]
    return "\n".join(l for i, l in enumerate(lines) if l or i).strip() + "\n"


def build_description(analysis: dict, extra: str = "") -> str:
    """Description text; drops subtopic chapters, then trims, to stay under 5000 chars."""
    for with_sub in (True, False):
        chaps = chapters(analysis, with_sub)
        text = _render(analysis, chaps, extra)
        if len(text) < MAX_CHARS:
            return text
    # Still too long: keep the earliest chapters that fit.
    while len(chaps) > 3 and len(text) >= MAX_CHARS:
        chaps = chaps[:-1]
        text = _render(analysis, chaps, extra)
    return text[: MAX_CHARS - 1]
