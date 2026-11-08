# AGENTS.md — transcript-forge

Guidance for coding agents working in this repo.

## What this repo is

Two-pass transcript distillation: a parser pass that segments a transcript and attributes speakers,
a frame pass that shapes extraction per use case (interview / meeting / teaching), and a quote gate
that rejects generated text containing quotes not present verbatim in the source.

| Path | Role |
|---|---|
| `transcript_forge/cli.py` | Entry point: `frames`, `extract`, `quote-gate`. |
| `transcript_forge/frames.py` | Frame definitions; each frame declares headings the extractor must reach. |
| `transcript_forge/` (parser) | Segmentation, speaker attribution, output JSON. |
| `examples/sample_meeting.txt` | Synthetic transcript used by tests and CI. Never replace it with real data. |
| `tests/` | `unittest` suite, offline, stub LLM. |

## Invariants — do not break these

1. **The quote gate is the product.** `quote-gate` must exit non-zero on any quote that is not a
   verbatim substring of the source. Loosening it (fuzzy match, normalising punctuation away,
   "close enough") destroys the repo's only real guarantee.
2. **Frames must be reachable.** Every heading a frame declares has to be produced by the extractor;
   `cli frames` prints `OK` per frame and CI asserts exactly three. Adding a frame means adding its
   headings *and* a test that the extractor reaches them.
3. **No network in tests.** The LLM is injected; a stub replies from a fixture. A test that needs a
   live endpoint belongs in `docs/`, run by hand.
4. **`examples/` is synthetic.** Never paste a real transcript, a client call, or a recording
   summary into this repo.

## Commands

```bash
python3 -m pip install -e .
python3 -m unittest discover -s tests -v          # 12 tests
python3 -m transcript_forge.cli frames            # 3 frames, all OK
python3 -m transcript_forge.cli extract examples/sample_meeting.txt
python3 -m transcript_forge.cli quote-gate out.md examples/sample_meeting.txt
```

Same list as `.github/workflows/ci.yml`. Run it before claiming success.

## Style

- Parser output is a stable JSON shape (`segment_count`, `speakers`, `segments`); additive changes
  only — tests and downstream users read those keys.
- Keep generated-text handling in the gate, not in the frame prompts. Prompts ask; the gate proves.
