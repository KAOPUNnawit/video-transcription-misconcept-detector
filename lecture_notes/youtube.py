"""Assemble the YouTube description (intro, chapter timestamps, hashtags) from the analysis.

Claude writes the parts in analysis["youtube"]. This module puts them together and enforces
YouTube's rules whatever came back: no < or > anywhere (YouTube rejects the description), the
first chapter at 0:00, chapters ascending, at least 3, each at least 10 s long, and the whole
text under 5000 characters. If Claude's chapters are unusable (or the analysis.json predates
the "youtube" field), chapters are rebuilt from the topic map.
"""

from __future__ import annotations

import re

MAX_CHARS = 5000
MIN_GAP = 10  # YouTube: each chapter at least 10 s long
MAX_HASHTAGS = 15  # YouTube ignores every hashtag when there are more than 15

# YouTube rejects < and >. Arrows and comparisons become look-alikes; the order matters.
_ANGLE = [("<=>", "⇔"), ("<->", "↔"), ("<--", "←"), ("-->", "→"), ("<-", "←"), ("->", "→"),
          ("=>", "⇒"), ("<=", "≤"), (">=", "≥"), ("<<", "≪"), (">>", "≫"), ("<", "＜"), (">", "＞")]
_TIMESTAMP = re.compile(r"^\s*(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?")
_TIME_PREFIX = re.compile(_TIMESTAMP.pattern + r"\s*[-–—:|]?\s*")


def clean(text: str) -> str:
    """Replace every < and > so YouTube accepts the text."""
    for bad, good in _ANGLE:
        text = text.replace(bad, good)
    return text


def length(text: str) -> int:
    """Length as a JavaScript counter sees it (UTF-16 units): emoji count as 2."""
    return len(text.encode("utf-16-le")) // 2


def _secs(hms: str) -> int | None:
    try:
        parts = [float(p) for p in str(hms).strip().split(":")]
    except ValueError:
        return None
    if not 1 <= len(parts) <= 3 or any(p < 0 for p in parts):
        return None
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return int(sec)


def _stamp(sec: int) -> str:
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _title(text: str) -> str:
    text = " ".join(str(text).split())  # one line
    return clean(_TIME_PREFIX.sub("", text)).strip(" -–—•")


def _fix(items: list[tuple[int | None, str]], duration: float | None) -> list[tuple[int, str]]:
    """Apply YouTube's chapter rules to (seconds, title) pairs."""
    last_ok = duration - MIN_GAP if duration else None
    out: list[tuple[int, str]] = []
    for sec, title in sorted((s, t) for s, t in items if s is not None and t):
        if not out:
            out.append((0, title))  # YouTube requires the first chapter at 0:00
        elif (sec - out[-1][0] >= MIN_GAP and title != out[-1][1]
              and (last_ok is None or sec <= last_ok)):
            out.append((sec, title))
    return out


def chapters(analysis: dict, duration: float | None = None) -> list[tuple[int, str]]:
    """Claude's YouTube chapters; falls back to the topic map if fewer than 3 survive."""
    yt = analysis.get("youtube") or {}
    topics = analysis.get("topics", [])
    main = [(_secs(t.get("start", "")), _title(t.get("title", ""))) for t in topics]
    subs = [(_secs(s.get("time", "")), _title(s.get("title", "")))
            for t in topics for s in t.get("subtopics", [])]
    candidates = [
        _fix([(_secs(c.get("time", "")), _title(c.get("title", ""))) for c in yt.get("chapters", [])],
             duration),
        _fix(main, duration),
        _fix(main + subs, duration),
    ]
    return next((c for c in candidates if len(c) >= 3), max(candidates, key=len))


def _intro(analysis: dict) -> str:
    yt = analysis.get("youtube") or {}
    text = str(yt.get("intro") or analysis.get("youtube_summary") or analysis.get("overview") or "")
    # A line starting with a time would be read by YouTube as part of the chapter list.
    lines = [ln.rstrip() for ln in text.strip().splitlines() if not _TIMESTAMP.match(ln)]
    return clean(re.sub(r"\n{3,}", "\n\n", "\n".join(lines))).strip()


def _hashtags(analysis: dict) -> list[str]:
    raw = (analysis.get("youtube") or {}).get("hashtags") or analysis.get("hashtags") or []
    out: list[str] = []
    for h in raw:
        tag = "#" + clean("".join(str(h).split())).replace("#", "")
        if len(tag) > 1 and tag not in out:
            out.append(tag)
    return out[:MAX_HASHTAGS]


def _render(intro: str, extra: str, chaps: list[tuple[int, str]], tags: list[str]) -> str:
    chap_block = "\n".join(["⏱️ Chapters"] + [f"{_stamp(s)} {t}" for s, t in chaps]) if chaps else ""
    return "\n\n".join(b for b in (intro, extra, chap_block, " ".join(tags)) if b) + "\n"


def build_description(analysis: dict, extra: str = "", duration: float | None = None) -> str:
    """Ready-to-paste description. `extra` (the lecturer's links) goes above the chapters."""
    intro, tags, chaps = _intro(analysis), _hashtags(analysis), chapters(analysis, duration)
    extra = clean(extra.strip())
    text = _render(intro, extra, chaps, tags)
    if length(text) >= MAX_CHARS:  # keep only the hook line of the intro
        intro = intro.split("\n", 1)[0]
        text = _render(intro, extra, chaps, tags)
    while length(text) >= MAX_CHARS and len(chaps) > 3:
        # Merge the chapter closest to the one before it, so the whole video stays covered.
        i = min(range(1, len(chaps)), key=lambda k: chaps[k][0] - chaps[k - 1][0])
        del chaps[i]
        text = _render(intro, extra, chaps, tags)
    while length(text) >= MAX_CHARS:  # only a huge `extra` gets here: drop whole lines from the end
        cut = text.rstrip("\n").rfind("\n")
        text = text[: cut + 1] if cut > 0 else text[: len(text) - (length(text) - MAX_CHARS + 1)]
    return text
