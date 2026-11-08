"""Command-line interface for transcript-forge."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .analyze import analyze, load_config
from .brief import coverage, load_config as load_brief_config, run as run_briefs
from .citations import load_config as load_citation_config, verify_files
from .anchors import anchor_gate, load_anchor_index
from .distill import resolve_model, run_one
from .extract import parse, quote_gate, to_dict
from .frames import FRAMES, build_prompt, validate_frame
from .llm import EndpointError, ModelError, load_env, resolve_endpoint, resolve_key


def _cmd_citecheck(args):
    try:
        config = load_citation_config(args.config)
    except Exception as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    report = verify_files(args.artifact, config)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for result in report["files"]:
            status = "PASS" if result["ok"] else "FAIL"
            source = result["source"] or "(no source resolved)"
            print(f"{status} {result['path']} ({result['pairs_checked']} pair(s)) source={source}")
            for finding in result["findings"]:
                where = f"line {finding['line']}" if finding["line"] else "file"
                print(f"  FINDING {finding['kind']} ({where}): {finding['detail']}")
        print(f"TOTAL FINDINGS: {report['total_findings']} "
              f"({report['files_failed']}/{len(report['files'])} file(s) failed)")
    return 1 if report["total_findings"] else 0


def _cmd_extract(args):
    text = Path(args.path).read_text(encoding="utf-8", errors="replace")
    transcript = parse(text)
    data = to_dict(transcript)
    if args.out:
        Path(args.out).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    print(f"format={data['format']} segments={data['segment_count']} "
          f"speakers={len(data['speakers'])}")
    for name, stats in data["speaker_stats"].items():
        print(f"  {name}: {stats['turns']} turns, {stats['words']} words, "
              f"{stats['avg_words_per_turn']} words/turn")
    return 0


def _cmd_distill(args):
    env = load_env()
    base = resolve_endpoint(args.base_url, env)
    key = resolve_key(env)
    model = resolve_model(base, key, args.model)
    anchors = load_anchor_index(args.anchors) if args.anchors else None
    sources = []
    target = Path(args.path)
    if target.is_dir():
        sources = sorted(p for p in target.glob("*.txt") if p.is_file())
        sources += sorted(p for p in target.glob("*.md") if p.is_file())
    else:
        sources = [target]
    if not sources:
        print("no transcript files found", file=sys.stderr)
        return 2
    failures = 0
    for source in sources:
        out_dir = Path(args.out) / source.stem if args.out else source.parent / f"distill-{source.stem}"
        try:
            result: dict[str, Any] = run_one(source, out_dir, frame=args.frame, base=base, key=key,
                                             model=model, max_tokens=args.max_tokens,
                                             timeout=args.timeout, force=args.force,
                                             max_chars=args.max_chars, anchors=anchors)
        except (EndpointError, ModelError) as exc:
            print(f"[fail] {source.name}: {exc}", file=sys.stderr)
            failures += 1
            continue
        print(f"[{result['status']}] {source.name} frame={result.get('frame')} -> {out_dir}")
        if result.get("truncated"):
            print(f"  SOURCE TRUNCATED: read {result['source_chars_read']} of {result['source_chars']} chars")
        if result.get("rerun_reason"):
            print("  " + result["rerun_reason"])
        if result.get("passA", {}).get("missing_sections"):
            print("  missing sections: " + ", ".join(result["passA"]["missing_sections"]))
        if result.get("passA", {}).get("fabricated_anchors"):
            print("  fabricated anchors: " + ", ".join(result["passA"]["fabricated_anchors"]))
        if result["status"] != "OK":
            failures += 1
    return 1 if failures else 0


def _cmd_analyze(args):
    text = Path(args.path).read_text(encoding="utf-8", errors="replace")
    config = load_config(args.config)
    data = analyze(parse(text), config, window=args.window)
    if args.out:
        Path(args.out).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    print(f"format={data['format']} segments={data['segments']} "
          f"speakers={len(data['speaker_counts'])}")
    if data["suspect_labels"]:
        print("  suspect labels kept: " + ", ".join(sorted(data["suspect_labels"])))
    for name, entry in data["speaker_dynamics"]["profiles"].items():
        print(f"  {name}: {entry['turns']} turns ({entry['turn_share']:.0%} of floor), "
              f"{entry['avg_turn_words']} words/turn")
    if data["topics"]["clusters"]:
        print("  topics: " + ", ".join(f"{k}={v}" for k, v in
                                       list(data["topics"]["clusters"].items())[:6]))
    print(f"  practices={len(data['practices'])} metaphor passages={data['metaphors']['passages']} "
          f"claims={data['propositions']['total_found']}"
          + (" (truncated)" if data["propositions"]["truncated"] else "")
          + f" sentiment={data['sentiment']['direction']} ({data['sentiment']['overall_valence']:+.2f})")
    return 0


def _cmd_frames(_args):
    for name in sorted(FRAMES):
        gaps = validate_frame(name)
        flag = "OK" if not gaps else f"UNREACHABLE HEADINGS: {gaps}"
        print(f"{name:10s} {flag}")
    return 0


def _cmd_quote_gate(args):
    artifact = Path(args.artifact).read_text(encoding="utf-8", errors="replace")
    source = Path(args.source).read_text(encoding="utf-8", errors="replace")
    misses = quote_gate(artifact, source)
    if not misses:
        print(f"quote gate clean: every quoted span occurs in {Path(args.source).name}")
        return 0
    print(f"quote gate FAILED: {len(misses)} quoted span(s) not found verbatim")
    for span in misses:
        print(f"  - {span[:120]}")
    return 1


def _cmd_anchor_gate(args):
    index = load_anchor_index(args.index)
    artifact = Path(args.artifact).read_text(encoding="utf-8", errors="replace")
    reading = anchor_gate(artifact, index)
    if reading["invalid"]:
        print(f"anchor gate FAILED: {len(reading['invalid'])} cited anchor(s) not in the index")
        for name in reading["invalid"]:
            print(f"  - {name}")
        return 1
    if not reading["cited"]:
        print("anchor gate: no anchors cited (nothing to verify)")
        return 0
    print(f"anchor gate clean: {len(reading['used'])} cited anchor(s) all exist in the index")
    return 0


def _cmd_brief(args):
    config = load_brief_config(args.config)
    if args.coverage:
        reading = coverage(args.source, args.source + ([args.out] if args.out else []), config)
        print(json.dumps(reading, indent=2))
        return 0
    report = run_briefs(args.source, out_dir=args.out, config=config,
                        target=args.target, force=args.force)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "ok" else 1


def build_parser():
    parser = argparse.ArgumentParser(
        prog="transcript-forge",
        description="Two-pass transcript distillation with verbatim-quote fidelity.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="parse a transcript and print structural stats")
    extract.add_argument("path")
    extract.add_argument("--out", help="write parsed JSON here")
    extract.set_defaults(func=_cmd_extract)

    distill = sub.add_parser("distill", help="run the two-pass distill + audit")
    distill.add_argument("path", help="transcript file or a directory of .txt/.md files")
    distill.add_argument("--frame", choices=sorted(FRAMES), help="default: auto-detect")
    distill.add_argument("--out", help="output root directory")
    distill.add_argument("--base-url", help="OpenAI-compatible base URL")
    distill.add_argument("--model", help="served model id (default: first served model)")
    distill.add_argument("--max-tokens", type=int, default=16000)
    distill.add_argument("--timeout", type=int, default=900)
    distill.add_argument("--force", action="store_true", help="overwrite an existing pass A")
    distill.add_argument("--max-chars", type=int, default=180000,
                         help="hard cap on source characters; truncation is reported")
    distill.add_argument("--anchors", help="JSON anchor index; cites must be [[id]] from it")
    distill.set_defaults(func=_cmd_distill)

    frames = sub.add_parser("frames", help="list frames and check their section invariant")
    frames.set_defaults(func=_cmd_frames)

    analyse = sub.add_parser("analyze", help="deterministic structural analysis, no model call")
    analyse.add_argument("path")
    analyse.add_argument("--config", help="JSON config overriding topic/practice/lexicon defaults")
    analyse.add_argument("--window", type=int, default=20, help="segments per sentiment window")
    analyse.add_argument("--out", help="write analysis JSON here")
    analyse.set_defaults(func=_cmd_analyze)

    brief = sub.add_parser("brief", help="write deterministic briefs for transcripts, no model call")
    brief.add_argument("--source", action="append", required=True,
                       help="directory of transcripts (repeatable)")
    brief.add_argument("--out", help="brief output directory (default: beside each source)")
    brief.add_argument("--config", help="JSON config: frameworks, exclude_frontmatter, aliases")
    brief.add_argument("--target", help="only this stem")
    brief.add_argument("--force", action="store_true", help="overwrite existing briefs")
    brief.add_argument("--coverage", action="store_true",
                       help="report which sources have a brief instead of writing")
    brief.set_defaults(func=_cmd_brief)

    gate = sub.add_parser("quote-gate", help="verify every quoted span exists in the source")
    gate.add_argument("artifact")
    gate.add_argument("source")
    gate.set_defaults(func=_cmd_quote_gate)

    anchors = sub.add_parser("anchor-gate", help="verify every cited [[anchor]] exists in the index")
    anchors.add_argument("artifact")
    anchors.add_argument("index")
    anchors.set_defaults(func=_cmd_anchor_gate)

    cite = sub.add_parser("citecheck", help="verify quote/line citations against the source")
    cite.add_argument("artifact", nargs="+", help="analysis markdown file(s)")
    cite.add_argument("--config", help="JSON config: source keys, section labels, search roots")
    cite.add_argument("--json", action="store_true")
    cite.set_defaults(func=_cmd_citecheck)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
