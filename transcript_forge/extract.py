"""Transcript parsing, speaker statistics, and the verbatim-quote gate.

Three input shapes are handled, because call tools export differently:

* ``timestamped`` -- ``00:12 - Speaker Name`` followed by that speaker's lines.
* ``colon``       -- ``Speaker Name: text`` per line (Fathom's markdown export).
* ``plain``       -- no speaker labels at all; paragraphs become unnamed turns.

The parser never guesses a speaker. An unlabelled transcript yields ``speaker=None``
and the speaker stages are legitimately unavailable -- forcing attribution would
manufacture content.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

TS_RE = re.compile(r"^\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*[-\u2013\u2014]\s*(.+?)\s*$")
COLON_RE = re.compile(r"^\s*([A-Z][A-Za-z0-9.'\- ]{1,38}):\s+(.+)$")
QUOTED_RE = re.compile(r"[\"\u201c]([^\"\u201d]{12,400})[\"\u201d]")


@dataclass
class Segment:
    timestamp: str
    speaker: str | None
    text: str


@dataclass
class Transcript:
    segments: list[Segment] = field(default_factory=list)
    format: str = "plain"

    @property
    def speakers(self):
        seen = []
        for segment in self.segments:
            if segment.speaker and segment.speaker not in seen:
                seen.append(segment.speaker)
        return seen


def strip_frontmatter(text):
    """Drop a leading YAML block so provenance metadata is not parsed as speech."""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4:]
    return text


def detect_format(text):
    lines = text.splitlines()
    stamped = sum(1 for line in lines if TS_RE.match(line))
    colon = sum(1 for line in lines if COLON_RE.match(line))
    if stamped >= 3:
        return "timestamped"
    if colon >= 3:
        return "colon"
    return "plain"


def _parse_timestamped(lines):
    segments = []
    current = None
    for line in lines:
        match = TS_RE.match(line)
        if match:
            if current:
                segments.append(current)
            rest = match.group(2).strip()
            # "00:12 - Speaker: text" or "00:12 - Speaker" with text on later lines.
            speaker, separator, inline = rest.partition(":")
            current = Segment(timestamp=match.group(1),
                              speaker=speaker.strip(),
                              text=inline.strip() if separator else "")
            continue
        if current is None:
            continue
        if line.strip():
            current.text = (current.text + " " + line.strip()).strip()
    if current:
        segments.append(current)
    return [s for s in segments if s.text]


def _parse_colon(lines):
    segments = []
    current = None
    for line in lines:
        match = COLON_RE.match(line)
        if match:
            if current:
                segments.append(current)
            current = Segment(timestamp="", speaker=match.group(1).strip(), text=match.group(2).strip())
            continue
        if current is None:
            continue
        if line.strip():
            current.text = (current.text + " " + line.strip()).strip()
    if current:
        segments.append(current)
    return [s for s in segments if s.text]


def _parse_plain(text):
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    return [Segment(timestamp="", speaker=None, text=block) for block in blocks]


def parse(text):
    body = strip_frontmatter(text)
    shape = detect_format(body)
    lines = body.splitlines()
    if shape == "timestamped":
        segments = _parse_timestamped(lines)
    elif shape == "colon":
        segments = _parse_colon(lines)
    else:
        segments = _parse_plain(body)
    return Transcript(segments=segments, format=shape)


def speaker_stats(transcript):
    """Per-speaker turns, words, and mean words per turn."""
    stats = {}
    for segment in transcript.segments:
        key = segment.speaker or "(unlabelled)"
        entry = stats.setdefault(key, {"turns": 0, "words": 0})
        entry["turns"] += 1
        entry["words"] += len(segment.text.split())
    for entry in stats.values():
        entry["avg_words_per_turn"] = round(entry["words"] / max(entry["turns"], 1), 1)
    return stats


def to_dict(transcript):
    return {
        "format": transcript.format,
        "segment_count": len(transcript.segments),
        "speakers": transcript.speakers,
        "speaker_stats": speaker_stats(transcript),
        "segments": [
            {"timestamp": s.timestamp, "speaker": s.speaker, "text": s.text}
            for s in transcript.segments
        ],
    }


def _normalise(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_gate(artifact, source):
    """Return quoted spans in ``artifact`` that do not occur verbatim in ``source``.

    Every phrase the analysis puts in quotation marks must exist in the raw capture.
    A reconstruction in quote marks is a fabricated quote, and it is the single most
    damaging thing an analysis document can contain.

    Punctuation at the *edges* of a span is ignored (``"Ridgeline migration,"`` still
    matches ``the Ridgeline migration.``) because that is a typographic choice, not a
    change to the words. Everything inside the span must match.
    """
    haystack = _normalise(source)
    misses = []
    for match in QUOTED_RE.finditer(artifact):
        span = _normalise(match.group(1)).strip(" ,.;:!?\u2026")
        if span and span not in haystack:
            misses.append(match.group(1))
    return misses
