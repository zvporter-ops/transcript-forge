"""Deterministic structural analysis of a parsed transcript — no model in the loop.

``extract`` answers "who spoke, how much"; this module answers "what shape is the
conversation". Everything here is counting and pattern matching over the segments, so it
is reproducible, offline, and cheap enough to run on every capture. That is also its
limit: it reports **signals**, not readings. A speaker who says "I think" is not thereby
making a claim worth keeping, and a passage containing "like a" is not necessarily a
metaphor.

Five defects are fixed relative to the script this replaces, each pinned by a test:

* **Substring counting.** ``text.count(keyword)`` matched ``art`` inside ``partial`` and
  ``we`` inside ``were``, inflating every topic cluster. Terms are counted on word
  boundaries now.
* **A mislabelled metaphor breakdown.** ``by_speaker`` reported *segments per speaker*,
  not metaphors per speaker, so the loudest speaker always looked the most figurative.
* **Triple-counted metaphors.** A segment matching three markers was counted three times,
  and ``by_type`` counted markers rather than passages.
* **Sentiment over distinct words.** ``set(window.split())`` collapsed repetition and kept
  punctuation, so "good," never matched ``good`` and "love love love" scored once.
* **Truncated-key deduplication.** Propositions were deduplicated on their first 50
  characters, so two different claims sharing an opening were merged and one was lost.

Domain vocabulary — topic clusters, practice patterns, metaphor domains, sentiment lexicon
— lives in a config dict, not in the source. ``load_config`` merges a JSON file over the
defaults and rejects unknown keys rather than silently ignoring them.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

WORD_RE = re.compile(r"[a-z0-9']+")

DEFAULT_CONFIG = {
    "noise_speakers": ["(unlabelled)", "unlabelled", "unknown", "_", "interviewer"],
    "speaker_aliases": {},
    "topic_clusters": {
        "planning": ["plan", "schedule", "timeline", "deadline", "milestone", "roadmap"],
        "risk": ["risk", "blocker", "issue", "problem", "failure", "rollback", "downtime"],
        "ownership": ["own", "owner", "responsible", "assign", "accountable", "who"],
        "money": ["budget", "cost", "price", "quote", "spend", "invoice", "contract"],
        "people": ["team", "hire", "support", "customer", "client", "stakeholder"],
        "process": ["process", "workflow", "step", "review", "approval", "handoff"],
        "learning": ["learn", "understand", "practice", "exercise", "teach", "insight"],
    },
    "practices": [
        {"name": "review", "pattern": r"\b(?:code|design|architecture)\s+review\b"},
        {"name": "retrospective", "pattern": r"\bretro(?:spective)?\b"},
        {"name": "walkthrough", "pattern": r"\bwalk\s?through\b"},
        {"name": "pairing", "pattern": r"\bpair(?:ing|ed)?\s+(?:session|work|programming)\b"},
    ],
    "metaphor_markers": {
        "explicit": r"\bmetaphor\b",
        "simile": r"\b(?:like|as)\s+(?:an?|if)\s+",
        "seems-like": r"\b(?:seems|feels|looks)\s+(?:like|as\s+though)\b",
    },
    "metaphor_domains": {
        "journey": ["journey", "path", "road", "walk", "travel"],
        "conflict": ["battle", "fight", "war", "enemy"],
        "structure": ["foundation", "structure", "building", "wall", "door"],
        "nature": ["tree", "water", "fire", "wind", "stone", "root"],
        "light-dark": ["light", "dark", "shadow", "black", "white"],
    },
    "sentiment": {
        "positive": ["good", "great", "clear", "agree", "helpful", "thanks", "safe",
                     "support", "comfortable", "confident", "love", "fine", "yes"],
        "negative": ["bad", "blocked", "risk", "problem", "worry", "concern", "fail",
                     "failure", "angry", "confused", "unclear", "no", "cannot", "hate"],
    },
    "claim_patterns": [
        r"\bi\s+(?:believe|think|feel|know|realize|realise|found|noticed|learned|learnt)\b",
        r"\bwe\s+(?:need|should|must|can|cannot|do\s+not|are\s+not)\b",
        r"\bthis\s+(?:is|means|shows|creates|requires|demands)\b",
        r"\bthe\s+(?:truth|reality|fact|principle|rule|pattern)\b",
        r"\bit\s+(?:seems|appears|feels|is|was|has|creates)\b",
    ],
}

CONFIG_KEYS = set(DEFAULT_CONFIG)


def load_config(path=None):
    """Merge a JSON config over the defaults. Unknown keys raise rather than being ignored."""
    config = {key: (value.copy() if isinstance(value, dict) else list(value))
              for key, value in DEFAULT_CONFIG.items()}
    if not path:
        return config
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(raw) - CONFIG_KEYS
    if unknown:
        raise ValueError("unknown config keys: %s" % ", ".join(sorted(unknown)))
    for key, value in raw.items():
        if isinstance(config[key], dict):
            config[key].update(value)
        else:
            config[key] = value
    for item in config["practices"]:
        re.compile(item["pattern"])
    return config


def tokens(text):
    return WORD_RE.findall(text.lower())


def term_counter(terms):
    """Compiled word-boundary matchers for a list of terms, including multi-word ones."""
    return [(term, re.compile(r"\b%s\b" % re.escape(term.lower()))) for term in terms]


def count_terms(text, matchers):
    """Total occurrences of any term, matched on word boundaries."""
    joined = " ".join(tokens(text))
    return sum(len(pattern.findall(joined)) for _, pattern in matchers)


def clean_segments(segments, config):
    """Drop explicit noise labels, apply aliases, and flag labels that look like ASR junk.

    Nothing is deleted for looking suspicious: a two-letter or all-caps label may be a real
    person, and silently dropping speech is worse than keeping a noisy label. Suspect labels
    are reported instead so a human can decide.
    """
    noise = {name.lower() for name in config["noise_speakers"]}
    aliases = config["speaker_aliases"]
    cleaned = []
    counts = Counter()
    suspect = Counter()
    for segment in segments:
        name = (segment.speaker or "").strip()
        if name.lower() in noise:
            continue
        if name.isdigit():
            continue
        name = aliases.get(name, name) or "(unlabelled)"
        if name != "(unlabelled)" and (len(name) < 3 or name.isupper()):
            suspect[name] += 1
        counts[name] += 1
        cleaned.append(segment.__class__(timestamp=segment.timestamp, speaker=name, text=segment.text))
    return cleaned, dict(counts), dict(suspect)


def speaker_dynamics(segments):
    """Per-speaker turns and length, plus who dominated the floor."""
    profiles = defaultdict(lambda: {"turns": 0, "words": 0})
    for segment in segments:
        entry = profiles[segment.speaker or "(unlabelled)"]
        entry["turns"] += 1
        entry["words"] += len(segment.text.split())
    result = {}
    for name, entry in profiles.items():
        result[name] = {"turns": entry["turns"], "words": entry["words"],
                        "avg_turn_words": round(entry["words"] / max(entry["turns"], 1), 1)}
    total_turns = sum(entry["turns"] for entry in result.values())
    for entry in result.values():
        entry["turn_share"] = round(entry["turns"] / total_turns, 3) if total_turns else 0.0
    ranked = sorted(result, key=lambda name: (-result[name]["turns"], name))
    return {
        "profiles": result,
        "dominant_speaker": ranked[0] if ranked else None,
        "most_words": max(result, key=lambda name: result[name]["words"]) if result else None,
        "turn_count": total_turns,
    }


def topics(segments, config, passages=3):
    """Cluster keyword hits per topic, with the strongest passages per cluster."""
    matchers = {name: term_counter(terms) for name, terms in config["topic_clusters"].items()}
    scores = Counter()
    best = defaultdict(list)
    for segment in segments:
        for name, compiled in matchers.items():
            hits = count_terms(segment.text, compiled)
            if not hits:
                continue
            scores[name] += hits
            best[name].append((hits, segment.speaker or "(unlabelled)", segment.text[:150]))
    ranked = dict(sorted(scores.items(), key=lambda item: (-item[1], item[0])))
    top = {}
    for name, rows in best.items():
        rows.sort(key=lambda row: (-row[0], row[1]))
        top[name] = [{"hits": hits, "speaker": speaker, "text": text}
                     for hits, speaker, text in rows[:passages]]
    return {"clusters": ranked, "top_passages": top}


def practices(segments, config):
    """Named practices mentioned, with who mentioned them and a short context."""
    compiled = [(item["name"], re.compile(item["pattern"], re.IGNORECASE))
                for item in config["practices"]]
    found = {}
    for segment in segments:
        for name, pattern in compiled:
            matches = pattern.findall(segment.text)
            if not matches:
                continue
            entry = found.setdefault(name, {"mentions": 0, "speakers": [], "contexts": []})
            entry["mentions"] += len(matches)
            speaker = segment.speaker or "(unlabelled)"
            if speaker not in entry["speakers"]:
                entry["speakers"].append(speaker)
            if len(entry["contexts"]) < 3:
                entry["contexts"].append({"speaker": speaker,
                                          "snippet": segment.text[:200].replace("\n", " ")})
    return sorted(({"practice": name, **data} for name, data in found.items()),
                  key=lambda row: (-row["mentions"], row["practice"]))


def metaphors(segments, config):
    """Passages carrying figurative markers, counted once per passage per marker type."""
    markers = [(name, re.compile(pattern, re.IGNORECASE))
               for name, pattern in config["metaphor_markers"].items()]
    domains = {name: term_counter(terms) for name, terms in config["metaphor_domains"].items()}
    by_type = Counter()
    by_speaker = Counter()
    hits = []
    for segment in segments:
        matched = [name for name, pattern in markers if pattern.search(segment.text)]
        if not matched:
            continue
        for name in matched:
            by_type[name] += 1
        by_speaker[segment.speaker or "(unlabelled)"] += 1
        hits.append({"speaker": segment.speaker or "(unlabelled)",
                     "types": matched, "text": segment.text[:200].replace("\n", " ")})
    domain_counts = {name: count_terms(" ".join(s.text for s in segments), compiled)
                     for name, compiled in domains.items()}
    return {
        "passages": len(hits),
        "by_type": dict(sorted(by_type.items(), key=lambda item: (-item[1], item[0]))),
        "by_speaker": dict(sorted(by_speaker.items(), key=lambda item: (-item[1], item[0]))),
        "domains": dict(sorted(domain_counts.items(), key=lambda item: (-item[1], item[0]))),
        "examples": hits[:5],
    }


def sentiment_trajectory(segments, config, window=20):
    """Valence per window of segments, counting repeated words and ignoring punctuation."""
    positive = term_counter(config["sentiment"]["positive"])
    negative = term_counter(config["sentiment"]["negative"])
    windows = []
    for start in range(0, len(segments), max(window, 1)):
        chunk = segments[start:start + window]
        text = " ".join(segment.text for segment in chunk)
        pos = count_terms(text, positive)
        neg = count_terms(text, negative)
        total = pos + neg
        windows.append({
            "segment_start": start,
            "segment_end": start + len(chunk),
            "speakers": len({segment.speaker for segment in chunk}),
            "positive": pos,
            "negative": neg,
            "valence": round((pos - neg) / total, 2) if total else 0.0,
        })
    scored = [row["valence"] for row in windows if row["positive"] + row["negative"]]
    overall = round(sum(scored) / len(scored), 2) if scored else 0.0
    direction = "flat"
    if len(scored) >= 2:
        delta = scored[-1] - scored[0]
        direction = "rising" if delta > 0.15 else "falling" if delta < -0.15 else "flat"
    return {"window": window, "windows": windows, "overall_valence": overall,
            "direction": direction}


def propositions(segments, config, limit=100):
    """Passages containing a claim marker, deduplicated on the whole text.

    ``truncated`` is reported rather than silently capping, because a dropped claim is a
    lost claim and the caller should know the list is not exhaustive.
    """
    compiled = [re.compile(pattern, re.IGNORECASE) for pattern in config["claim_patterns"]]
    seen = set()
    items = []
    for segment in segments:
        text = " ".join(segment.text.split())
        if not any(pattern.search(text) for pattern in compiled):
            continue
        key = " ".join(tokens(text))
        if not key or key in seen:
            continue
        seen.add(key)
        items.append({"speaker": segment.speaker or "(unlabelled)",
                      "text": text[:300],
                      "timestamp": segment.timestamp})
    return {"items": items[:limit], "total_found": len(items),
            "truncated": len(items) > limit}


def analyze(transcript, config=None, window=20):
    """Run every deterministic stage over a parsed transcript."""
    config = config or load_config()
    cleaned, counts, suspect = clean_segments(transcript.segments, config)
    return {
        "format": transcript.format,
        "raw_segments": len(transcript.segments),
        "segments": len(cleaned),
        "speaker_counts": counts,
        "suspect_labels": suspect,
        "speakers": transcript.speakers,
        "speaker_dynamics": speaker_dynamics(cleaned),
        "topics": topics(cleaned, config),
        "practices": practices(cleaned, config),
        "metaphors": metaphors(cleaned, config),
        "sentiment": sentiment_trajectory(cleaned, config, window=window),
        "propositions": propositions(cleaned, config),
    }
