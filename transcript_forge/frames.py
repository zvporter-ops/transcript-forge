"""Frame registry: a frame is a prompt plus the headings its output must contain.

A frame is the only place domain knowledge enters the pipeline. The distiller is
generic; swapping the frame changes what it extracts and what shape the result
must take.

The section invariant matters: if a frame declares headings that its prompt never
asks for, the model will not emit them and the completeness check will pass
against a document that was never requested. ``validate_frame`` enforces that
every declared heading appears in the frame's prompt.
"""

from __future__ import annotations

MEETING_PROMPT = """You are an analyst reading a recorded working call. Extract what the \
participants actually decided, committed to, and left open. This is a business record, not a summary.

RULES
- Use only the transcript. If something is implied but never said, say "thin evidence" rather than \
inferring it.
- Never attribute a number, deadline, decision, or belief that is not stated in the text.
- Only verbatim transcript spans keep quotation marks. Paraphrase goes in italics. Do not put quote \
marks around a reconstruction.
- Timestamps only where the source provides them. Do not invent one.
- Distinguish a decision (settled) from a preference (expressed) from an action (someone accepted a task).

Output Markdown with exactly these sections:
## Call Overview
## Participants & Dynamics
## Decisions & Commitments
## Risks & Open Loops
## Key Quotes (verbatim)
## Action Items"""

TEACHING_PROMPT = """You are an analyst reading a recorded lesson or training session. Reconstruct the \
method as taught, at a fidelity a written manual cannot give: sequence, wording, demonstration, and where \
the live teaching departs from any published material.

RULES
- Use only the transcript. Where evidence is thin, write "thin evidence" rather than filling the gap.
- Never attribute a rule, belief, or action that is not in the text.
- Only verbatim transcript spans keep quotation marks. Paraphrase goes in italics.
- Separate a framework that is merely named from one actually taught in this session.
- Timestamps only where the source provides them.

Output Markdown with exactly these sections:
## Lesson Overview
## Teaching Sequence (timestamps where present)
## Frameworks & Instruments Named
## Practices & Demonstrations
## Key Quotes (verbatim)
## Open Questions"""

INTERVIEW_PROMPT = """You are an analyst reading a recorded interview or discovery conversation. Extract \
what the subject asserted about themselves, their situation, and their constraints, and separate \
first-hand claims from second-hand reports.

RULES
- Use only the transcript. Mark anything unsupported as "thin evidence".
- Never attribute a fact the subject did not state.
- Only verbatim transcript spans keep quotation marks. Paraphrase goes in italics.
- Flag contradictions between two statements by the same person.

Output Markdown with exactly these sections:
## Conversation Overview
## Subject Background
## Claims & Evidence
## Constraints & Motivations
## Contradictions
## Key Quotes (verbatim)"""

FRAMES = {
    "meeting": {
        "prompt": MEETING_PROMPT,
        "sections": [
            "## Call Overview",
            "## Participants & Dynamics",
            "## Decisions & Commitments",
            "## Risks & Open Loops",
            "## Key Quotes",
            "## Action Items",
        ],
        "keywords": [
            "decision", "agree", "budget", "revenue", "client", "contract", "deadline",
            "ship", "hire", "invoice", "scope", "risk", "owner", "next step",
        ],
    },
    "teaching": {
        "prompt": TEACHING_PROMPT,
        "sections": [
            "## Lesson Overview",
            "## Teaching Sequence",
            "## Frameworks & Instruments Named",
            "## Practices & Demonstrations",
            "## Key Quotes",
            "## Open Questions",
        ],
        "keywords": [
            "lesson", "teach", "demonstrate", "exercise", "framework", "model",
            "student", "practice", "drill", "example", "step", "technique",
        ],
    },
    "interview": {
        "prompt": INTERVIEW_PROMPT,
        "sections": [
            "## Conversation Overview",
            "## Subject Background",
            "## Claims & Evidence",
            "## Constraints & Motivations",
            "## Contradictions",
            "## Key Quotes",
        ],
        "keywords": [
            "i think", "i felt", "my background", "we tried", "used to", "because",
            "family", "health", "money", "job", "worried",
        ],
    },
}


def validate_frame(name):
    """Return declared headings that the frame's prompt never asks for."""
    frame = FRAMES[name]
    return [heading for heading in frame["sections"] if heading not in frame["prompt"]]


def auto_frame(text):
    """Cheap keyword router so a mixed recording is not forced through one lens."""
    lowered = text.lower()
    scores = {}
    for name, frame in FRAMES.items():
        scores[name] = sum(lowered.count(word) for word in frame["keywords"])
    best = max(scores, key=lambda name: scores[name])
    return best if scores[best] > 0 else "meeting"


def build_prompt(name):
    if name not in FRAMES:
        raise KeyError(f"unknown frame {name!r}; choose from {sorted(FRAMES)}")
    return FRAMES[name]["prompt"]
