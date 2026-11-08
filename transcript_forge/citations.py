"""Quote/line-citation verification for analysis documents.

An analysis page cites its source like ``Ana: "the ladder is not linear" [L42]``. This module checks
that the quote exists where it says it does, that the speaker label matches the source's own label,
and that ``_`` was not used to attribute a turn to a named person.

Seven defects came out of the script this replaces, each pinned by a test:

* **A hardcoded personal vault path** was one of the source-resolution bases.
* **A dead snake_case branch.** ``tok = m.group(0)`` was always the lone ``_`` (the lookarounds are
  not part of the match), so ``if "_" in tok and re.search("[A-Z]", tok)`` could never fire —
  ``Ana_Marie: "..."`` slipped through as unattributable.
* **Bold labels were invisible.** ``**Ana:** hello`` did not match the inline-label pattern, because
  the pattern demanded whitespace immediately after the colon.
* **An unpaired quote absorbed every cite on its line.** When no cite sat within 40 characters, the
  quote was checked against all of them, so a fabricated quote could pass on one unrelated cite and
  a real one could be flagged against another. Such quotes are reported as ``UNCITED-QUOTE``.
* **The whole file was re-normalised inside the per-quote loop**, so the dislocation scan was
  O(quotes × lines) with a full regex pass each time.
* **Section-label exclusions were hardcoded** ("Key Themes", "Opening", ...). They are configuration
  now, empty by default.
* **A source cited only as prose** (a backticked path in the body) was accepted silently. It resolves
  and verifies, but the missing header is reported.

Findings are dicts (``kind``, ``line``, ``detail``) so callers can filter and count by kind.
"""

from __future__ import annotations

import json
import pathlib
import re

DEFAULT_SOURCE_KEYS = ("Source", "Transcript")
DEFAULT_TRAIL_HEADING = "Verification trail"
DEFAULT_WINDOW = 2
DEFAULT_MIN_FRAGMENT = 6
NEAR_CHARS = 40

QUOTE_RE = re.compile(r'(?:"|\u201c)([^"\u201d\n]{4,240})(?:"|\u201d)')
CITE_RE = re.compile(
    r"\[L(\d+)(?:\s*[\u2013\-]\s*L?(\d+))?\]"
    r"|(?<![A-Za-z0-9_])(?:[Ll]ine[s]?|[Ll][Ll])\s+(\d+)(?:\s*[\u2013\-]\s*(?:L)?(\d+))?(?![0-9])"
    r"|(?<![A-Za-z0-9_.])L(\d+)(?:\s*[\u2013\-]\s*L?(\d+))?(?![\d.])"
    r"|(?<![A-Za-z0-9_])l\.(\d+)(?:\s*[\u2013\-]\s*l?\.?(\d+))?(?![\d.])"
)
INLINE_LABEL_RE = re.compile(r"^\*{0,2}([A-Z][A-Za-z .\-]{1,28}?)\*{0,2}:\*{0,2}\s*\S")
OWN_LABEL_RE = re.compile(r"^\*{0,2}([A-Z][A-Za-z .\-]{1,28}?)\*{0,2}\s*$")
# a transcript line may open with its own timestamp before the speaker label
TIMESTAMP_PREFIX_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\s*(?:[-\u2013\u2014]\s*)?")
ANALYSIS_LABEL_RE = re.compile(r"([A-Z][A-Za-z .\-]{1,28})\s*:\s*[\"'\u201c]?\s*$")
PROSE_SOURCE_RE = re.compile(r"`((?:raw|reports)/[\w./:%\- ]+?\.(?:txt|md))`")

CONFIG_KEYS = {"source_keys", "section_labels", "trail_heading", "window", "search_roots",
               "min_fragment"}


class CitationConfigError(ValueError):
    """Raised when a citation-check config contains unknown keys or bad types."""


def load_config(path=None):
    """Defaults merged with a JSON config; unknown keys raise."""
    config = {
        "source_keys": list(DEFAULT_SOURCE_KEYS),
        "section_labels": [],
        "trail_heading": DEFAULT_TRAIL_HEADING,
        "window": DEFAULT_WINDOW,
        "search_roots": [],
        "min_fragment": DEFAULT_MIN_FRAGMENT,
    }
    if not path:
        return config
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise CitationConfigError("config must be a JSON object")
    unknown = set(payload) - CONFIG_KEYS
    if unknown:
        raise CitationConfigError("unknown config keys: %s" % ", ".join(sorted(unknown)))
    for key in ("source_keys", "section_labels", "search_roots"):
        if key in payload:
            value = payload[key]
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise CitationConfigError("%s must be a list of strings" % key)
            config[key] = value
    for key in ("window", "min_fragment"):
        if key in payload:
            value = payload[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise CitationConfigError("%s must be a non-negative integer" % key)
            config[key] = value
    if "trail_heading" in payload:
        if not isinstance(payload["trail_heading"], str):
            raise CitationConfigError("trail_heading must be a string")
        config["trail_heading"] = payload["trail_heading"]
    return config


def norm(text):
    """Lowercase, collapse whitespace, unify quotes, drop a trailing ellipsis."""
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("\u201c", '"').replace("\u201d", '"'))
    return re.sub(r"\s+", " ", text).strip().lower().rstrip("\u2026").strip()


def fragments(quote, min_fragment=DEFAULT_MIN_FRAGMENT):
    """Ellipsis-fused quotes exist as separate fragments in the source.

    A quote written ``"first part ... second part"`` is one citation but two passages; each fragment
    is verified rather than demanding a contiguous match that the source cannot contain.
    """
    parts = [norm(part) for part in re.split(r"\s*(?:\u2026|\.\.\.)\s*", quote)]
    return [part for part in parts if len(part) >= min_fragment]


def parse_cites(line):
    """[(start, end, lo, hi)] for every line citation on the line."""
    out = []
    for match in CITE_RE.finditer(line):
        first = match.group(1) or match.group(3) or match.group(5) or match.group(7)
        if first is None:
            continue
        second = match.group(2) or match.group(4) or match.group(6) or match.group(8)
        lo, hi = int(first), int(second or first)
        if hi < lo:
            lo, hi = hi, lo
        out.append((match.start(), match.end(), lo, hi))
    return out


def quotes_with_cites(line):
    """(pairs, unpaired): a quote takes its nearest cite, or none if nothing is adjacent.

    The original gave an unpaired quote every cite on the line, which let a fabricated quote pass on
    an unrelated cite and flagged real ones against the wrong line.
    """
    cites = parse_cites(line)
    pairs, unpaired = [], []
    for match in QUOTE_RE.finditer(line):
        after = [c for c in cites if 0 <= c[0] - match.end() <= NEAR_CHARS]
        before = [c for c in cites if 0 <= match.start() - c[1] <= NEAR_CHARS]
        if after:
            chosen = min(after, key=lambda c: c[0])
        elif before:
            chosen = min(before, key=lambda c: match.start() - c[1])
        else:
            unpaired.append(match.group(1))
            continue
        pairs.append((match.group(1), line[:match.start()], [(chosen[2], chosen[3])]))
    return pairs, unpaired


def speaker_of(src_lines, index, section_labels=()):
    """The speaker who owns ``src_lines[index]``.

    Inline labels may be bold (``**Ana:** text``) or plain; a label-only line above an indented
    continuation counts when it is not a section heading from ``section_labels``.
    """
    if index < 0 or index >= len(src_lines):
        return None
    line = src_lines[index]
    stripped = TIMESTAMP_PREFIX_RE.sub("", line.strip())
    match = INLINE_LABEL_RE.match(stripped)
    if match:
        name = match.group(1).strip()
        if name not in section_labels:
            return name
    if line.startswith("  ") or line.startswith("\t"):
        for back in range(0, 4):
            probe = index - back
            if probe < 0:
                break
            candidate = TIMESTAMP_PREFIX_RE.sub("", src_lines[probe].strip())
            own = OWN_LABEL_RE.match(candidate)
            if not own:
                continue
            name = own.group(1).strip()
            # a sentence is not a speaker label: reject terminal punctuation, which would
            # otherwise let any capitalised line above indented text claim the turn
            if name.endswith((".", "!", "?")) or len(name.split()) > 4:
                continue
            if name not in section_labels:
                return name
    return None


def under_assigns_person(line):
    """``_`` used in speaker-label position, or a snake_case name token doing the same.

    The original's snake_case branch could never fire: ``m.group(0)`` was always the bare ``_``.
    """
    if re.search(r"(?:^|\s)\*{0,2}_\*{0,2}\s*:\s*\*{0,2}\s*[\"\u201c]", line):
        return True
    if re.search(r"(?:^|\s)_\s+[A-Z][a-z]+\s*:", line):
        return True
    for match in re.finditer(r"(?:^|\s)(\*{0,2}[A-Za-z]+(?:_[A-Za-z]+)+\*{0,2})\s*:\s*[\"\u201c]", line):
        token = match.group(1).strip("*")
        if re.search(r"[A-Z]", token):
            return True
    return False


def _squash(text):
    return re.sub(r"\s+", "", text)


def _contains(blob, needle):
    """Substring test tolerant of dropped or merged spaces (PDF-converted sources)."""
    if needle in blob:
        return True
    if needle.replace(" ", "_") in blob.replace(" ", "_"):
        return True
    squashed = _squash(needle)
    return bool(squashed) and squashed in _squash(blob)


def resolve_source(document_path, text, config):
    """(source_path, finding_detail_or_None) for the source this document cites."""
    lines = text.splitlines()
    keys = config["source_keys"]
    header_re = re.compile(r"^\s*\*{0,2}(?:%s)\*{0,2}:?\*{0,2}\s*(\S.*?)\*{0,2}\s*$"
                           % "|".join(re.escape(key) for key in keys))
    candidate, prose = None, None
    for line in lines[:15]:
        match = header_re.match(line)
        if match:
            candidate = match.group(1).strip().strip("`")
            break
        embedded = PROSE_SOURCE_RE.search(line)
        if embedded:
            candidate, prose = embedded.group(1), embedded.group(1)
            break
    if candidate is None:
        return None, None
    bases = [pathlib.Path(document_path).parent] + [pathlib.Path(root) for root in config["search_roots"]]
    probe = pathlib.Path(candidate)
    if probe.is_absolute():
        bases = [pathlib.Path("/")]
        probe = pathlib.Path(str(probe).lstrip("/"))
    for base in bases:
        found = pathlib.Path(base) / probe
        if found.is_file():
            detail = None
            if prose:
                detail = ("source %r given only as prose mention, not a '%s:' header line "
                          "(resolved and checked anyway)" % (prose, keys[0]))
            return found.resolve(), detail
    return None, None


def verify_file(path, config=None):
    """Verify one analysis document. Returns {path, source, findings, pairs_checked, ok}."""
    config = config or load_config()
    path = pathlib.Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    findings = []

    def add(kind, line_no, detail):
        findings.append({"kind": kind, "line": line_no, "detail": detail})

    cited = [(index, line) for index, line in enumerate(lines)
             if parse_cites(line) and QUOTE_RE.search(line)]

    source_path, prose_detail = resolve_source(path, text, config)
    if prose_detail:
        add("MISSING-SOURCE-HEADER", None, prose_detail)
    if source_path is None:
        if cited:
            add("MISSING-SOURCE-HEADER", None,
                "%d quote+line-cite pair(s) with no resolvable source header — cites unverifiable "
                "as written" % len(cited))
        return {"path": str(path), "source": None, "findings": findings,
                "pairs_checked": 0, "ok": not findings}

    src_lines = source_path.read_text(encoding="utf-8", errors="replace").splitlines()
    src_norm = [norm(line) for line in src_lines]
    squashed_file = _squash(" ".join(src_lines).lower())

    trail_re = re.compile(r"^#+\s*%s\s*$" % re.escape(config["trail_heading"]), re.I)
    has_trail = any(trail_re.match(line.strip()) for line in lines)
    if cited and not has_trail:
        add("NO-TRAIL", None, "%d quote+line-cite pair(s) but no '## %s' section"
            % (len(cited), config["trail_heading"]))

    window = config["window"]
    min_fragment = config["min_fragment"]
    section_labels = set(config["section_labels"])
    checked = 0

    for index, line in cited:
        line_no = index + 1
        if under_assigns_person(line):
            add("UNATTRIBUTABLE-USED", line_no,
                "'_' turn marker used while assigning or obscuring a named speaker: %s"
                % line.strip()[:140])
        pairs, unpaired = quotes_with_cites(line)
        for quote in unpaired:
            add("UNCITED-QUOTE", line_no,
                "%r has no line citation within %d characters — not verified"
                % (quote[:60], NEAR_CHARS))
        for quote, prefix, cites in pairs:
            quoted = norm(quote)
            quoted_underscored = quoted.replace(" ", "_")
            for lo, hi in cites:
                checked += 1
                if lo > len(src_lines):
                    add("QUOTE-NOT-FOUND", line_no,
                        "%r cites L%d but the source has only %d lines"
                        % (quote[:60], lo, len(src_lines)))
                    continue
                lo_c, hi_c = max(1, lo), min(hi, len(src_lines))
                w_lo, w_hi = max(0, lo_c - 1 - window), min(len(src_lines), hi_c + window)
                window_text = " ".join(src_lines[w_lo:w_hi]).lower()
                parts = fragments(quote, min_fragment)

                found = (quoted in window_text
                         or quoted_underscored in window_text.replace(" ", "_"))
                if not found and parts:
                    found = all(_contains(window_text, part) for part in parts)
                if not found:
                    dislocated = None
                    for offset, source_line in enumerate(src_norm):
                        if len(quoted) >= 8 and quoted in source_line:
                            dislocated = offset + 1
                            break
                        if parts and all(part in source_line for part in parts):
                            dislocated = offset + 1
                            break
                    if dislocated is None and len(quoted) >= 12 and not parts:
                        if _squash(quote) in squashed_file:
                            dislocated = "elsewhere in the file"
                    if dislocated is not None:
                        add("QUOTE-DISLOCATED", line_no,
                            "%r exists at source L%s, not at cited L%d%s — check the cite, not "
                            "the quote" % (quote[:60], dislocated, lo_c,
                                           "-%d" % hi_c if hi_c != lo_c else ""))
                    else:
                        actual = " / ".join(w.strip()[:70] for w in src_lines[w_lo:w_hi][:4])
                        add("QUOTE-NOT-FOUND", line_no,
                            "%r not found in source L%d%s (found: %s)"
                            % (quote[:60], lo_c, "-%d" % hi_c if hi_c != lo_c else "",
                               (actual or "(out of range)")[:160]))
                anchor = None
                for offset in range(w_lo, w_hi):
                    source_line = src_lines[offset].lower()
                    if quoted in source_line or quoted_underscored in source_line.replace(" ", "_"):
                        anchor = offset
                        break
                if anchor is None:
                    anchor = min(lo_c - 1, len(src_lines) - 1)
                real = speaker_of(src_lines, anchor, section_labels)
                label_match = ANALYSIS_LABEL_RE.search(" " + prefix)
                if real and label_match:
                    label = label_match.group(1).strip().strip("_").replace("_", " ").strip()
                    if label and label.lower() != real.lower():
                        add("WRONG-ATTRIBUTION", line_no,
                            "quote labelled %r but source says %r (L%d)"
                            % (label, real, anchor + 1))

    return {"path": str(path), "source": str(source_path), "findings": findings,
            "pairs_checked": checked, "ok": not findings}


def verify_files(paths, config=None):
    """Verify many documents; returns a report with per-file results and counts by kind."""
    config = config or load_config()
    results = [verify_file(path, config) for path in paths]
    counts = {}
    for result in results:
        for finding in result["findings"]:
            counts[finding["kind"]] = counts.get(finding["kind"], 0) + 1
    return {
        "files": results,
        "files_failed": sum(1 for result in results if not result["ok"]),
        "pairs_checked": sum(result["pairs_checked"] for result in results),
        "counts": counts,
        "total_findings": sum(counts.values()),
    }
