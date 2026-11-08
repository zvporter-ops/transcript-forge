"""Deterministic transcript briefs: themes, quotes, word counts, and coverage accounting.

No model call. The brief says what is in the file and refuses to invent decisions or open questions.

Four defects came out of the script this replaces, each pinned by a test:

* **``run()`` read ``sys.argv``.** ``if dest.exists() and not force and "--force" not in sys.argv``
  means a library call's behaviour depended on how the process was launched — importing the module
  and calling ``run(force=False)`` still overwrote files if ``--force`` appeared anywhere on the
  command line. Overwrite refusal is a parameter now, nothing else.
* **Briefs briefed briefs.** The scan took every ``*.md`` in the directory and only filtered names
  afterwards, so a brief whose name did not match the filter produced ``brief - brief - brief - …``.
  Anything matching the brief prefix is excluded before the file is ever opened.
* **Frameworks were detected in frontmatter.** Routing metadata and injected action lines were
  scanned along with the body, so a framework named in a tag counted as a theme of the call.
  Detection runs on the body only.
* **Coverage searched one directory.** ``source_has_brief`` globbed a single folder, so briefs
  written elsewhere read as gaps. Coverage takes every brief directory it is given and normalises
  ``:``/``_``/space/hyphen before comparing.

Domain vocabulary is configuration, not code: framework names, the frontmatter key that marks a
non-target capture, and stem aliases all come from a JSON config.
"""

from __future__ import annotations

import datetime
import json
import pathlib
import re

CONFIG_KEYS = {
    "frameworks", "exclude_frontmatter", "brief_prefix", "media_suffixes",
    "source_suffixes", "ignored_names", "stem_aliases", "quote_markers", "max_quotes",
}

DEFAULT_CONFIG = {
    "frameworks": [],
    "exclude_frontmatter": {},
    "brief_prefix": "brief - ",
    "media_suffixes": [".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".bmp", ".tiff"],
    "source_suffixes": [".txt", ".md"],
    "ignored_names": [],
    "stem_aliases": {},
    "quote_markers": ['"', "'", "\u201c", "\u2018"],
    "max_quotes": 5,
}

FRONTMATTER_RE = re.compile(r"\A\s*---\s*\n(.*?)\n---\s*", re.S)
TURN_HEADER_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})? - ", re.M)
INLINE_QUOTE_RE = re.compile('["“]([^"“”]{4,})["”]|‘([^‘’]{4,})’')


def load_config(path=None):
    """Merge a JSON config over the defaults. Unknown keys raise rather than being ignored."""
    config = {}
    for key, value in DEFAULT_CONFIG.items():
        if isinstance(value, dict):
            config[key] = dict(value)
        elif isinstance(value, list):
            config[key] = list(value)
        else:
            config[key] = value
    if not path:
        return config
    raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    unknown = set(raw) - CONFIG_KEYS
    if unknown:
        raise ValueError("unknown config keys: %s" % ", ".join(sorted(unknown)))
    for key, value in raw.items():
        if isinstance(DEFAULT_CONFIG[key], dict):
            config[key] = dict(value)
        elif isinstance(DEFAULT_CONFIG[key], list):
            config[key] = list(value)
        else:
            config[key] = value
    return config


def split_frontmatter(text):
    """(frontmatter block or '', body). The body is what every detector reads."""
    match = FRONTMATTER_RE.match(text)
    if not match:
        return "", text
    return match.group(1), text[match.end():]


def is_excluded_capture(text, config):
    """True when the frontmatter marks this capture as outside the target corpus.

    ``exclude_frontmatter`` maps a key to the value that means "not this kind of call", e.g.
    ``{"shadow_hunter": "false"}``. A missing key keeps the capture in scope.
    """
    frontmatter, _ = split_frontmatter(text)
    if not frontmatter or not config["exclude_frontmatter"]:
        return False
    for key, value in config["exclude_frontmatter"].items():
        pattern = r"^%s:\s*%s\s*$" % (re.escape(key), re.escape(str(value)))
        if re.search(pattern, frontmatter, re.M | re.I):
            return True
    return False


def detect_frameworks(text, config):
    """Framework names present in the body, matched as names.

    Matching is case-sensitive and word-bounded on purpose: ``map`` the verb is not ``MAP`` the
    framework, and ``maps to these pillars`` is not a mention of the framework either.
    """
    _, body = split_frontmatter(text)
    found = []
    for name in config["frameworks"]:
        if re.search(r"\b%s\b" % re.escape(name), body):
            found.append(name)
    return found


SPEAKER_LABEL_RE = re.compile(r"^[^:]{1,60}:\s*")


def spoken_words(text):
    """Words actually spoken: timestamps, speaker labels, and injected action items excluded.

    Speech usually sits *on* the turn line (``00:12 - Ana: text``), so dropping header lines
    entirely reported zero spoken words for a 29-turn transcript. The timestamp and the speaker
    label are stripped; the rest of the line is counted.
    """
    _, body = split_frontmatter(text)
    lines = body.splitlines()
    heads = [index for index, line in enumerate(lines) if TURN_HEADER_RE.match(line)]
    if not heads:
        return len(body.split())
    total = 0
    for index, line in enumerate(lines):
        if index < heads[0]:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("ACTION ITEM"):
            continue
        if TURN_HEADER_RE.match(stripped):
            stripped = TURN_HEADER_RE.sub("", stripped)
            stripped = SPEAKER_LABEL_RE.sub("", stripped)
        if not stripped:
            continue
        total += len(re.sub(r"\s+", " ", stripped).split())
    return total


def extract_quotes(text, config):
    """Quoted spans from the body, plus list items as a fallback, capped by ``max_quotes``.

    Quoted speech in a transcript sits *inside* a turn line (``00:03 - Ana: "the map is not the
    territory"``), so a rule that only looked at lines beginning with a quote character found
    nothing on real captures. Inline double and curly quotes are matched anywhere in the body;
    line-initial single quotes are still honoured for bullet-style notes.
    """
    _, body = split_frontmatter(text)
    maximum = config["max_quotes"]
    markers = tuple(config["quote_markers"])
    quotes = []
    seen = set()

    for match in INLINE_QUOTE_RE.finditer(body):
        span = (match.group(1) or match.group(2) or "").strip()
        if span and span not in seen:
            seen.add(span)
            quotes.append(span)
        if len(quotes) >= maximum:
            return quotes[:maximum]

    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or not stripped.startswith(markers):
            continue
        cleaned = stripped.strip("".join(markers)).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            quotes.append(cleaned)
        if len(quotes) >= maximum:
            return quotes[:maximum]

    for line in body.splitlines():
        stripped = line.strip()
        if not stripped.startswith(("- ", "* ")) or stripped.startswith(("---", "***")):
            continue
        cleaned = stripped.lstrip("-* ").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            quotes.append(cleaned)
        if len(quotes) >= maximum:
            break
    return quotes[:maximum]


def brief_for_text(text, source, date_label, config, today=None):
    """Structured brief for one transcript. Deterministic: same input, same brief."""
    today = today or datetime.date.today().isoformat()
    excluded = is_excluded_capture(text, config)
    return {
        "source": source,
        "date_label": date_label,
        "excluded": excluded,
        "words": len(text.split()),
        "spoken_words": spoken_words(text),
        "turn_headers": len(TURN_HEADER_RE.findall(text)),
        "frameworks": [] if excluded else detect_frameworks(text, config),
        "quotes": extract_quotes(text, config),
        "generated": today,
    }


def render_brief(brief, config):
    """Markdown brief. Says plainly that nothing was inferred."""
    lines = [
        "# Brief — %s" % brief.get("date_label", "unknown"),
        "",
        "> Generated: %s" % brief.get("generated", ""),
        "> Source: `%s`" % brief.get("source", ""),
        "> Words: %d (spoken: %d, turns: %d)" % (brief.get("words", 0),
                                                 brief.get("spoken_words", 0),
                                                 brief.get("turn_headers", 0)),
        "",
        "## Themes",
        "",
    ]
    if brief.get("excluded"):
        keys = ", ".join(sorted(config["exclude_frontmatter"]))
        lines.append("- Excluded capture (`%s` in frontmatter): framework detection was skipped, "
                     "so no themes are listed and none are implied." % keys)
    elif brief.get("frameworks"):
        lines.extend("- %s" % name for name in brief["frameworks"])
    else:
        lines.append("- No configured framework names detected in the body.")

    lines += ["", "## Quotes", ""]
    quotes = brief.get("quotes") or []
    if quotes:
        lines.extend("> %s" % quote for quote in quotes)
    else:
        lines.append("- No quoted lines detected.")

    lines += ["", "## Decisions / action items", "",
              "- Not inferred. This generator is deterministic and does not summarise or decide.",
              "", "## Open questions", "",
              "- Not inferred. See the analysis pass for questions grounded in the text.", ""]
    return "\n".join(lines)


def brief_filename(stem, config):
    return "%s%s.md" % (config["brief_prefix"], stem)


def is_brief_file(path, config):
    """Anything named like a brief, in any directory. Checked before opening the file."""
    return pathlib.Path(path).name.lower().startswith(config["brief_prefix"].lower())


def is_ignored_file(path, config):
    """Not a transcript: a brief, media, an ignored name, or a suffix outside ``source_suffixes``.

    The suffix rule matters: a directory of transcripts also holds JSON configs and indexes, and a
    scan that took every file briefed ``anchors.json`` as if it were a call.
    """
    path = pathlib.Path(path)
    if is_brief_file(path, config):
        return True
    if path.suffix.lower() in config["media_suffixes"]:
        return True
    if path.name in config["ignored_names"]:
        return True
    return path.suffix.lower() not in [suffix.lower() for suffix in config["source_suffixes"]]


def brief_key(stem):
    """Comparison key: casefolded, with ``:``/``_``/space/hyphen collapsed to one hyphen."""
    text = re.sub(r"[-]+", "-", str(stem).casefold().replace(":", "-").replace("_", "-").replace(" ", "-"))
    return text.strip("-")


def canonical_stem(stem, config):
    return config["stem_aliases"].get(stem, stem)


def coverage(source_dirs, brief_dirs, config):
    """Sources and their brief status, looking in every brief directory it is given."""
    sources = {}
    for directory in source_dirs:
        directory = pathlib.Path(directory)
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file() or is_ignored_file(path, config):
                continue
            stem = path.stem
            sources[stem] = {"source": str(path), "display": canonical_stem(stem, config)}

    brief_keys = set()
    for directory in brief_dirs:
        directory = pathlib.Path(directory)
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("%s*" % config["brief_prefix"])):
            name = path.name[len(config["brief_prefix"]):]
            if name.lower().endswith(".md"):
                name = name[:-3]
            brief_keys.add(brief_key(name))

    missing = []
    with_brief = 0
    for stem, meta in sources.items():
        wanted = {brief_key(stem), brief_key(canonical_stem(stem, config))}
        if stem.lower().endswith(".txt"):
            wanted.add(brief_key(stem[:-4]))
        has = bool(wanted & brief_keys)
        meta["has_brief"] = has
        if has:
            with_brief += 1
        else:
            missing.append(meta["display"])
    return {"total_sources": len(sources), "with_briefs": with_brief,
            "missing_briefs": sorted(missing)}


def run(source_dirs, out_dir=None, config=None, target=None, force=False, today=None):
    """Write briefs for every source. Returns what was written, skipped, and protected."""
    config = config or load_config()
    today = today or datetime.date.today().isoformat()
    out_dir = pathlib.Path(out_dir) if out_dir else None

    files = []
    for directory in source_dirs:
        directory = pathlib.Path(directory)
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file() or is_ignored_file(path, config):
                continue
            if target and path.stem != target and canonical_stem(path.stem, config) != target:
                continue
            files.append(path)

    report = {"status": "ok", "briefs": [], "skipped": [], "protected": []}
    if target and not files:
        report["status"] = "error"
        report["message"] = "target not found: %s" % target
        return report

    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            report["skipped"].append({"path": str(path), "reason": "unreadable: %s" % exc})
            continue
        brief = brief_for_text(text, str(path), path.stem, config, today=today)
        destination = (out_dir or path.parent) / brief_filename(path.stem, config)
        if destination.exists() and not force:
            report["protected"].append({
                "path": str(destination),
                "reason": "exists; pass --force to regenerate",
            })
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(render_brief(brief, config), encoding="utf-8")
        report["briefs"].append(str(destination))
    return report
