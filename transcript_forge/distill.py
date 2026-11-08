"""Two-pass distillation.

Pass A reads the transcript under a frame and produces the analysis.
Pass B receives the *full source again* plus Pass A's output and audits it:
omissions, quote mismatches, and claims the source does not support.

The two passes are independent reads of the same source on purpose. A model asked
to "check its own answer" tends to defend it; a model handed a document it did not
write and told to audit it behaves more like a reviewer.
"""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any

from .frames import FRAMES, auto_frame, build_prompt
from .llm import chat, discover_model

PASS_B_SYSTEM = """You are an exhaustive coverage-and-fidelity auditor.

You receive (1) a SOURCE transcript and (2) a DISTILLATION written by another analyst.

Audit it on three axes and report findings under exactly these headings:

## Coverage Gaps
Material in the source that the distillation omits and that a reader would need. Cite the source span.

## Quote Violations
Every phrase the distillation places in quotation marks that does not appear verbatim in the source. \
Quote the offending phrase and give the closest actual source text.

## Unsupported Claims
Statements in the distillation that the source does not support: invented numbers, attributed beliefs, \
inferred motives presented as fact, or timestamps that do not exist.

## Verdict
One line: PASS if none of the three sections has findings, otherwise REVISE, followed by the single \
highest-priority fix.

Rules: be concrete, cite spans, and do not rewrite the distillation. If a section has no findings, write \
"none" under it. Do not invent problems to appear thorough."""


def verify_sections(body, frame):
    """Headings the frame declares that the output is missing."""
    return [heading for heading in FRAMES[frame]["sections"] if heading not in body]


def run_one(source_path, out_dir, frame=None, base=None, key=None, model=None,
            max_tokens=16000, timeout=900, force=False) -> dict[str, Any]:
    """Distill one transcript. Returns a status dict, also written to disk."""
    source_path = Path(source_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pass_a_path = out_dir / "distill-passA.md"
    pass_b_path = out_dir / "distill-passB.md"
    if pass_a_path.exists() and not force:
        return {"source": str(source_path), "status": "SKIP", "note": "passA exists"}

    text = source_path.read_text(encoding="utf-8", errors="replace")
    chosen = frame or auto_frame(text)

    body_a, meta_a = chat(base, key, model, build_prompt(chosen),
                          f"Transcript file: {source_path.name}\n\n--- SOURCE BEGINS ---\n"
                          f"{text}\n--- SOURCE ENDS ---",
                          max_tokens=max_tokens, timeout=timeout)
    a_complete = meta_a.get("finish_reason") == "stop"
    missing = verify_sections(body_a, chosen)

    body_b, meta_b = chat(base, key, model, PASS_B_SYSTEM,
                          f"SOURCE FILE: {source_path.name}\n\n--- SOURCE BEGINS ---\n{text}\n"
                          f"--- SOURCE ENDS ---\n\n--- DISTILLATION TO AUDIT ---\n{body_a}",
                          max_tokens=max_tokens, timeout=timeout)
    b_complete = meta_b.get("finish_reason") == "stop"

    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    pass_a_path.write_text(
        "---\n"
        f"type: distill-passA\nsource: {source_path.name}\nframe: {chosen}\n"
        f"model: {meta_a.get('model')}\ngenerated: {stamp}\n"
        f"generation_complete: {str(a_complete).lower()}\n"
        "---\n\n" + body_a + "\n", encoding="utf-8")
    pass_b_path.write_text(
        "---\n"
        f"type: distill-passB-audit\nsource: {source_path.name}\nframe: {chosen}\n"
        f"model: {meta_b.get('model')}\ngenerated: {stamp}\n"
        f"generation_complete: {str(b_complete).lower()}\n"
        "---\n\n" + body_b + "\n", encoding="utf-8")

    status = "OK" if (a_complete and b_complete and not missing) else "INCOMPLETE"
    result = {
        "source": str(source_path),
        "frame": chosen,
        "status": status,
        "passA": {"complete": a_complete, "missing_sections": missing},
        "passB": {"complete": b_complete},
        "usage": [meta_a.get("usage", {}), meta_b.get("usage", {})],
    }
    (out_dir / "distill-status.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def resolve_model(base, key, requested=None):
    return requested or discover_model(base, key)
