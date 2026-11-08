# transcript-forge

Two-pass distillation with **verbatim-quote fidelity** for call transcripts. Runs against any
OpenAI-compatible endpoint — local vLLM, llama.cpp server, or a hosted API. Standard library only.

```
Pass A  read the transcript under a frame  ->  analysis
Pass B  read the source + Pass A's output  ->  audit (coverage gaps, quote violations, unsupported claims)
Gate    every quoted span in the analysis must exist in the source
```

## Why two passes

A single-shot "analyze this transcript" prompt produces a fluent document that quietly invents things:
a number nobody said, a decision nobody made, a quote stitched together from two sentences. The failure is
hard to see because the prose reads well.

The two passes are **independent reads of the same source** on purpose. A model asked to check its own answer
defends it; a model handed a document it did not write and told to audit it behaves like a reviewer.

The quote gate is mechanical, not model-based: it extracts every quoted span from the artifact and checks it
against the raw capture. A reconstruction in quotation marks is a fabricated quote, and that is the most
damaging thing an analysis can contain.

## Install

```bash
git clone <this repo> transcript-forge
cd transcript-forge
pip install -e .        # optional; installs the `transcript-forge` command
# no dependencies; Python 3.10+
```

## Configure

| Variable | Meaning |
|---|---|
| `SPARK_VLLM_BASE_URL` | OpenAI-compatible base URL, e.g. `http://localhost:8000/v1` |
| `SPARK_VLLM_API_KEY` | Bearer token (may be blank) |

Both are also read from `$HERMES_HOME/.env` if present. `--base-url` overrides.

## Use

```bash
# structural stats: format detection, segments, per-speaker turns/words
python3 -m transcript_forge.cli extract examples/sample_meeting.txt

# two-pass distill (frame auto-detected, or pass --frame meeting|teaching|interview)
python3 -m transcript_forge.cli distill examples/sample_meeting.txt --out out/

# verify a finished analysis against its source
python3 -m transcript_forge.cli quote-gate out/sample_meeting/distill-passA.md examples/sample_meeting.txt

# verify quote/line citations and speaker attribution in a written analysis
python3 -m transcript_forge.cli citecheck examples/citation-check.md
```

Output per transcript:

| File | Contents |
|---|---|
| `distill-passA.md` | the analysis, frontmatter records frame, model id, and whether generation completed |
| `distill-passB.md` | the audit: coverage gaps, quote violations, unsupported claims, verdict |
| `distill-status.json` | completeness flags, missing sections, token usage |

`status: OK` requires Pass A to finish with `finish_reason: stop`, Pass B to finish, **and** every heading the
frame declares to be present. A run that wrote two files but missed a section reports `INCOMPLETE`.

## Input formats

| Shape | Example | Handling |
|---|---|---|
| timestamped | `00:12 - Speaker: text` | speaker + timestamp parsed, continuation lines folded in |
| colon | `Speaker Name: text` | Fathom-style markdown export |
| plain | no labels | paragraphs become unnamed turns; speaker stages are reported as unavailable |

An unlabelled transcript yields `speaker=None`. The tool does not guess attribution — forcing speakers onto a
transcript that has none manufactures content.

## Frames

A frame is a prompt plus the headings its output must contain. The distiller is generic; the frame carries
the domain.

| Frame | Extracts |
|---|---|
| `meeting` | decisions vs preferences vs actions, risks and open loops, owners |
| `teaching` | the method as taught: sequence, named frameworks, demonstrations, departures from written material |
| `interview` | first-hand claims vs second-hand reports, constraints, contradictions |

Add a frame by appending to `FRAMES` in `transcript_forge/frames.py`. `validate_frame` enforces that every
declared heading actually appears in the prompt — a frame that declares headings it never asks for ships a
document whose shape was never requested, and the completeness check would pass against nothing.

## Citation check (no model call)

`citecheck` verifies a written analysis that cites its source by line — `Ana: "the ladder is not a
ladder at all" [L42]`:

| Finding | Meaning |
|---|---|
| `QUOTE-NOT-FOUND` | the quoted text is absent from the cited line ±2 |
| `QUOTE-DISLOCATED` | the quote exists elsewhere in the source — the cite is wrong, not the quote |
| `WRONG-ATTRIBUTION` | the speaker label before the quote is not the source's label for that line |
| `UNCITED-QUOTE` | a quoted span with no line citation within 40 characters |
| `UNATTRIBUTABLE-USED` | `_` used in speaker position, or a snake_case name token doing the same |
| `MISSING-SOURCE-HEADER` | citations present but no resolvable `Source:` header |
| `NO-TRAIL` | citations present but no `## Verification trail` section |

```bash
python3 -m transcript_forge.cli citecheck analysis.md --json
python3 -m transcript_forge.cli citecheck *.md --config examples/citation-config.json
```

Accepted cite forms: `[L12]`, `[L12-L15]`, `line 12`, `lines 12-15`, `L12`, `l.12`. A quote takes
only the citation nearest it; a quote with none adjacent is reported, never matched against every
cite on the line. Ellipsis-fused quotes (`"first ... second"`) verify fragment by fragment, and
matching is tolerant of the dropped spaces a PDF conversion leaves behind.

`_` means *unknowable*, not a person. When it is used to attribute a turn, the file fails.

Source resolution: a `Source:`/`Transcript:` header (keys configurable), then a backticked
`raw/...` path in the body — which resolves and verifies, but reports `MISSING-SOURCE-HEADER`
because prose is not a header. Relative paths resolve against the document, then `search_roots`
from config.

## Briefs (no model call)

`brief` writes a deterministic one-page brief per transcript: framework names present, quoted
spans, word and turn counts. It does not summarise, decide, or invent open questions — the brief
says so on its own face.

```bash
transcript-forge brief --source raw/ --out wiki/briefs/ --config examples/brief-config.json
transcript-forge brief --source raw/ --out wiki/briefs/ --coverage
```

Framework names, the frontmatter key that marks a capture as out of scope, and stem aliases all
come from JSON config; the package ships no domain vocabulary of its own.

```json
{
  "frameworks": ["RACI", "OKR"],
  "exclude_frontmatter": {"shadow_hunter": "false"},
  "stem_aliases": {"2026-04-11 session": "2026-04-11 Session"}
}
```

Four behaviours the original generator got wrong, each pinned by a test:

1. **It read `sys.argv` inside `run()`.** A library call's overwrite behaviour depended on how the
   process was launched: `run(force=False)` still overwrote if `--force` appeared on the command
   line. Overwrite refusal is a parameter now.
2. **Briefs briefed briefs.** Files named like briefs are excluded before being opened, so
   `brief - brief - brief - …` cannot recur.
3. **Frameworks were detected in frontmatter.** Routing metadata and injected action lines were
   scanned along with the body. Detection reads the body only.
4. **Coverage searched one directory.** Briefs written to another folder read as gaps. Coverage
   takes every directory it is given and normalises `:`/`_`/space/hyphen before comparing.

Quote extraction was also repaired: real transcripts put quoted speech *inside* a turn line
(`00:03 - Ana: "the map is not the territory"`), and the old rule only looked at lines that began
with a quote character, so it found nothing.

## The vLLM trap this repo exists to avoid

Reasoning models served by vLLM need two settings that fail **silently**:

1. **Thinking off belongs at the top level** of the request body as `chat_template_kwargs`. Nesting it inside
   `extra_body` is accepted by the HTTP layer and ignored by the server, so the model keeps thinking, spends
   the whole output budget on the trace, and returns `content: null` with `finish_reason: "length"`.
2. **`max_tokens` must cover thinking plus the answer.** Budgets of 4k–8k produce truncated or empty content
   on models that emit a long trace first. The default here is 16,000.

Both are handled in `transcript_forge/llm.py`.

## Structural analysis (no model)

`analyze` runs deterministic counting and pattern matching over a parsed transcript — useful
before any model touches it, because the numbers are reproducible and free:

```bash
transcript-forge analyze call.md --window 8 --out analysis.json
transcript-forge analyze call.md --config my-topics.json
```

It reports speaker dynamics (turns, share of floor, words per turn), topic clusters, named
practices, figurative passages, a sentiment trajectory per window, and claim-bearing passages.

Topic clusters, practice patterns, metaphor domains, the sentiment lexicon and the noise-speaker
list are **config, not source**. `--config` merges a JSON file over the defaults and rejects unknown
keys instead of silently ignoring them.

What it deliberately does not do:

- **No inference.** A passage with "I think" is reported as claim-shaped, not as a claim worth
  keeping. A passage with "like a" is reported as figurative, not as a metaphor with a meaning.
- **No silent deletion.** Speaker labels that look like ASR junk are reported under
  `suspect_labels` and kept. A two-letter label may be a real person, and dropping speech is worse
  than keeping a noisy label.
- **No hidden caps.** Proposition lists report `total_found` and `truncated`, so a capped list never
  looks complete.

Five defects are fixed relative to the script this was ported from, each pinned by a test: substring
term counting (`art` inside `partial`, `we` inside `were`), a `by_speaker` metaphor breakdown that
actually counted turns, triple-counted metaphors per passage, sentiment scored over distinct words
with punctuation attached, and proposition deduplication on a 50-character prefix.

## Anchors, source caps, staleness

Three guards that live in code rather than in the prompt:

**Anchors.** A long source usually has a stable external structure — handbook chapters, contract
clauses, spec sections. Pass an index and the distillation may only cite from it:

```bash
transcript-forge distill call.md --anchors handbook.json
transcript-forge anchor-gate out/distill-passA.md handbook.json
```

The prompt lists the valid ids and asks for `[[id]]` citations. `anchor-gate` then extracts every
`[[...]]` span and checks it against the index — the same mechanical shape as the quote gate. An
anchor that does not exist is a fabricated citation, and a run containing one is `INCOMPLETE`.
Index files are `[{"id": "ch01", "title": "..."}]` or `{"ch01": "..."}`; duplicate ids are refused.

**Source caps.** `--max-chars` (default 180000) truncates the source with an explicit marker in
the prompt and records `truncated: true` plus `source_chars_read` in the result. Silently sending a
prefix is worse than failing: both passes reason about part of the call and the quote gate compares
against the same prefix, so nothing can catch the omission.

**Staleness.** Pass A records a `source_sha`. Re-running against an unchanged source returns `SKIP`
and makes no model call. If the transcript changed, the old Pass A is kept as
`distill-passA.stale-<sha>.md` and the run repeats with a `rerun_reason` — an analysis that looks
current but describes an older export is the more dangerous failure.

## Verified

Run 2026-11-03 against a live vLLM endpoint:

- `extract` on the bundled sample → `format=timestamped segments=29 speakers=3` with per-speaker word counts.
- `extract` on a colon-format sample → `format=colon segments=4 speakers=2`.
- `distill` → `[OK] frame=meeting`, Pass A complete with all 6 declared sections, Pass B verdict `PASS`,
  2,319 + 3,855 tokens.
- `quote-gate` on the real output → clean (exit 0).
- `quote-gate` on a doctored copy containing an invented quote → 1 violation, exit 1.
- `frames` → all three frames report `OK` on the section invariant.

## Tests

```bash
python3 -m unittest discover -s tests -v    # 70 tests
```

CI runs the suite on Python 3.10 and 3.12, plus the frame invariant and a parser smoke test
(`.github/workflows/ci.yml`).

## Related

- [`hermes-ops`](https://github.com/zvporter-ops/hermes-ops) — watchdogs and health checks that keep the endpoint
  this pipeline calls alive
- [`cgp`](https://github.com/zvporter-ops/cgp) — the same "answer only from what was retrieved" discipline,
  applied to questions instead of transcripts
- [`hermes-skills`](https://github.com/zvporter-ops/hermes-skills) — the skill set this pipeline was extracted from

## License

MIT. See `LICENSE`.
