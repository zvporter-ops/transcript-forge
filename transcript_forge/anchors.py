"""Anchor indexes: make a distillation cite real locations instead of inventing them.

A long source often has a stable external structure — handbook chapters, contract clauses,
spec sections. Without being told what those anchors are, a model marks every claim
"unlocated" or invents plausible-looking ones. Both failures were observed on real runs:
530 claims and zero anchors on one pass, then confidently cited chapters that did not exist
on another.

The contract is mechanical and deliberately boring:

* the caller supplies an index of ``{"id", "title"}`` entries;
* the prompt lists those ids and says they are the only valid ones;
* the artifact must cite as ``[[id]]``;
* ``invalid_anchors`` extracts every ``[[...]]`` span and checks it against the index.

That last step is a gate, not a suggestion — the same shape as the quote gate. An anchor that
does not exist is a fabricated citation.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ANCHOR_RE = re.compile(r"\[\[([^\]|#]{1,64})\]\]")
MAX_PROMPT_ANCHORS = 400


def load_anchor_index(path):
    """Read an anchor index from JSON: a list of {id,title} objects or an id->title map.

    Raises ``ValueError`` on duplicate ids or missing fields, because a silently deduplicated
    index is how two different chapters end up sharing one citation.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        entries = [{"id": str(key), "title": str(value)} for key, value in raw.items()]
    elif isinstance(raw, list):
        entries = []
        for item in raw:
            if not isinstance(item, dict) or "id" not in item:
                raise ValueError("anchor entries need an 'id' field: %r" % (item,))
            entries.append({"id": str(item["id"]), "title": str(item.get("title", ""))})
    else:
        raise ValueError("anchor index must be a list or an object, got %s" % type(raw).__name__)

    seen = set()
    for entry in entries:
        if entry["id"] in seen:
            raise ValueError("duplicate anchor id: %s" % entry["id"])
        seen.add(entry["id"])
    if not entries:
        raise ValueError("anchor index is empty")
    return entries


def prompt_block(index):
    """The instruction injected into a frame prompt, bounded so it cannot crowd out the source."""
    shown = index[:MAX_PROMPT_ANCHORS]
    lines = ["", "## Valid anchors",
             "Cite locations as [[id]] using only the ids below. Do not invent an anchor,",
             "and do not cite one that is not in this list. If a claim cannot be placed,",
             "say so explicitly rather than guessing.", ""]
    lines += ["- [[%s]] %s" % (entry["id"], entry["title"]) for entry in shown]
    if len(index) > len(shown):
        lines.append("- (%d further anchors omitted from this prompt)" % (len(index) - len(shown)))
    return "\n".join(lines)


def used_anchors(artifact):
    """Anchor ids cited in the artifact, in first-seen order."""
    seen = []
    for match in ANCHOR_RE.finditer(artifact):
        name = match.group(1).strip()
        if name not in seen:
            seen.append(name)
    return seen


def invalid_anchors(artifact, index):
    """Cited anchors that do not exist in the index. Empty means the gate passes."""
    known = {entry["id"] for entry in index}
    return [name for name in used_anchors(artifact) if name not in known]


def anchor_gate(artifact, index):
    """Full reading: which anchors were used, which are fabricated, and whether any were used."""
    used = used_anchors(artifact)
    return {"used": used, "invalid": [name for name in used if name not in {e["id"] for e in index}],
            "clean": not invalid_anchors(artifact, index), "cited": bool(used)}
