"""Brief generation, overwrite refusal, recursion guard, and coverage accounting."""

import json
import pathlib
import sys
import tempfile
import unittest

from transcript_forge import brief

CONFIG = brief.load_config()
CONFIG["frameworks"] = ["MAP", "Five Domains", "RACI"]

TEXT = """\
---
shadow_hunter: false
tags: [MAP]
---
# Call 7

00:01 - Ana: how do you map it across the different departments?
00:02 - Ben: we ran the RACI with the leads, and the five domains came up.
00:03 - Ana: "the map is not the territory"
ACTION ITEM: send the deck
00:04 - Ben: it maps to these five pillars.
"""


class TestConfig(unittest.TestCase):
    def test_unknown_config_keys_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "c.json"
            path.write_text(json.dumps({"frameworks": ["X"], "nonsense": 1}))
            with self.assertRaises(ValueError):
                brief.load_config(path)

    def test_config_overrides_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "c.json"
            path.write_text(json.dumps({"frameworks": ["RACI"], "max_quotes": 2}))
            config = brief.load_config(path)
            self.assertEqual(config["frameworks"], ["RACI"])
            self.assertEqual(config["max_quotes"], 2)

    def test_defaults_ship_no_domain_vocabulary(self):
        self.assertEqual(brief.DEFAULT_CONFIG["frameworks"], [])


class TestDetection(unittest.TestCase):
    def test_framework_name_is_detected(self):
        self.assertIn("RACI", brief.detect_frameworks(TEXT, CONFIG))

    def test_lowercase_verb_is_not_the_framework(self):
        text = "00:01 - Ana: we will map the departments and it maps to pillars."
        self.assertNotIn("MAP", brief.detect_frameworks(text, CONFIG))

    def test_frontmatter_is_not_scanned(self):
        text = "---\ntags: [RACI]\n---\n00:01 - Ana: nothing named here."
        self.assertEqual(brief.detect_frameworks(text, CONFIG), [])

    def test_excluded_capture_skips_detection(self):
        config = dict(CONFIG, exclude_frontmatter={"shadow_hunter": "false"})
        self.assertTrue(brief.is_excluded_capture(TEXT, config))
        self.assertEqual(brief.brief_for_text(TEXT, "x.txt", "x", config)["frameworks"], [])

    def test_missing_frontmatter_key_keeps_capture_in_scope(self):
        text = "---\ntags: [a]\n---\n00:01 - Ana: RACI"
        self.assertFalse(brief.is_excluded_capture(text, dict(
            CONFIG, exclude_frontmatter={"shadow_hunter": "false"})))


class TestCounts(unittest.TestCase):
    def test_spoken_words_exclude_headers_and_action_items(self):
        # Timestamps and speaker labels are stripped; the words after them are spoken prose.
        # Injected action items are not.
        text = ("00:01 - Ana: one two three\n"
                "00:02 - Ben: four five\n"
                "ACTION ITEM: six seven eight nine\n")
        self.assertEqual(brief.spoken_words(text), 5)

    def test_speech_on_the_header_line_is_counted(self):
        text = "00:12 - Ana: the actual spoken sentence\n00:13 - Ben: and another one\n"
        self.assertEqual(brief.spoken_words(text), 7)

    def test_speaker_label_alone_adds_nothing(self):
        self.assertEqual(brief.spoken_words("00:01 - Ana:\n00:02 - Ben:\n"), 0)

    def test_spoken_words_without_headers_falls_back_to_all_words(self):
        self.assertEqual(brief.spoken_words("one two three"), 3)

    def test_turn_headers_counted(self):
        self.assertEqual(brief.brief_for_text(TEXT, "x", "x", CONFIG)["turn_headers"], 4)


class TestQuotes(unittest.TestCase):
    def test_inline_quoted_span_is_extracted(self):
        quotes = brief.extract_quotes(TEXT, CONFIG)
        self.assertIn("the map is not the territory", quotes)

    def test_curly_quotes_are_extracted(self):
        quotes = brief.extract_quotes("00:01 - Ana: \u201ca curly quote\u201d", CONFIG)
        self.assertEqual(quotes, ["a curly quote"])

    def test_duplicate_quotes_are_counted_once(self):
        text = '00:01 - Ana: "same line here"\n00:02 - Ben: "same line here"\n'
        self.assertEqual(brief.extract_quotes(text, CONFIG), ["same line here"])

    def test_max_quotes_is_respected(self):
        config = dict(CONFIG, max_quotes=1)
        self.assertEqual(len(brief.extract_quotes(TEXT, config)), 1)

    def test_list_items_are_a_fallback(self):
        config = dict(CONFIG, quote_markers=['"'])
        quotes = brief.extract_quotes("- first point\n- second point\n", config)
        self.assertEqual(quotes, ["first point", "second point"])

    def test_frontmatter_values_are_not_quotes(self):
        text = "---\ntitle: 'A title'\n---\n00:01 - Ana: plain line"
        self.assertEqual(brief.extract_quotes(text, CONFIG), [])


class TestRender(unittest.TestCase):
    def test_quote_is_rendered_without_a_stray_quote_character(self):
        b = brief.brief_for_text(TEXT, "x.txt", "x", CONFIG)
        rendered = brief.render_brief(b, CONFIG)
        self.assertIn("> the map is not the territory", rendered)
        self.assertNotIn('territory"', rendered)

    def test_render_states_nothing_was_inferred(self):
        rendered = brief.render_brief(brief.brief_for_text(TEXT, "x", "x", CONFIG), CONFIG)
        self.assertIn("Not inferred", rendered)

    def test_excluded_capture_says_detection_was_skipped(self):
        config = dict(CONFIG, exclude_frontmatter={"shadow_hunter": "false"})
        b = brief.brief_for_text(TEXT, "x", "x", config)
        rendered = brief.render_brief(b, config)
        self.assertIn("Excluded capture", rendered)
        self.assertNotIn("- RACI", rendered)

    def test_no_frameworks_is_stated_not_implied(self):
        rendered = brief.render_brief(brief.brief_for_text("plain text", "x", "x", CONFIG), CONFIG)
        self.assertIn("No configured framework names detected", rendered)


class TestFiles(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tf-brief-")
        self.root = pathlib.Path(self._tmp.name)
        self.src = self.root / "raw"
        self.out = self.root / "out"
        self.src.mkdir()
        self.out.mkdir()
        (self.src / "7_8_2026.txt").write_text(TEXT)

    def tearDown(self):
        self._tmp.cleanup()

    def test_brief_is_written(self):
        report = brief.run([self.src], out_dir=self.out, config=CONFIG, today="2026-01-01")
        self.assertEqual(len(report["briefs"]), 1)
        self.assertTrue((self.out / "brief - 7_8_2026.md").exists())

    def test_existing_brief_is_protected(self):
        existing = self.out / "brief - 7_8_2026.md"
        existing.write_text("hand written")
        report = brief.run([self.src], out_dir=self.out, config=CONFIG)
        self.assertEqual(len(report["protected"]), 1)
        self.assertEqual(existing.read_text(), "hand written")

    def test_force_overwrites(self):
        existing = self.out / "brief - 7_8_2026.md"
        existing.write_text("hand written")
        brief.run([self.src], out_dir=self.out, config=CONFIG, force=True)
        self.assertIn("Brief — 7_8_2026", existing.read_text())

    def test_force_is_a_parameter_not_argv(self):
        existing = self.out / "brief - 7_8_2026.md"
        existing.write_text("hand written")
        original = sys.argv
        sys.argv = ["tool", "--force"]
        try:
            report = brief.run([self.src], out_dir=self.out, config=CONFIG)
        finally:
            sys.argv = original
        self.assertEqual(len(report["protected"]), 1)
        self.assertEqual(existing.read_text(), "hand written")

    def test_briefs_are_never_briefed(self):
        (self.src / "brief - 7_8_2026.md").write_text("existing brief body")
        report = brief.run([self.src], out_dir=self.out, config=CONFIG)
        written = [pathlib.Path(p).name for p in report["briefs"]]
        self.assertEqual(written, ["brief - 7_8_2026.md"])
        self.assertNotIn("brief - brief", " ".join(written))

    def test_media_files_are_skipped(self):
        (self.src / "image.png").write_bytes(b"\x89PNG")
        report = brief.run([self.src], out_dir=self.out, config=CONFIG)
        self.assertEqual(len(report["briefs"]), 1)

    def test_non_transcript_suffixes_are_skipped(self):
        (self.src / "anchors.json").write_text("{}")
        report = brief.run([self.src], out_dir=self.out, config=CONFIG)
        names = [pathlib.Path(p).name for p in report["briefs"]]
        self.assertEqual(names, ["brief - 7_8_2026.md"])

    def test_source_suffixes_are_configurable(self):
        config = dict(CONFIG, source_suffixes=[".txt"])
        (self.src / "notes.md").write_text("00:01 - Ana: hi")
        report = brief.run([self.src], out_dir=self.out, config=config)
        names = [pathlib.Path(p).name for p in report["briefs"]]
        self.assertEqual(names, ["brief - 7_8_2026.md"])

    def test_target_not_found_is_an_error(self):
        report = brief.run([self.src], out_dir=self.out, config=CONFIG, target="absent")
        self.assertEqual(report["status"], "error")

    def test_target_selects_one_source(self):
        (self.src / "other.txt").write_text("00:01 - Ana: hello")
        report = brief.run([self.src], out_dir=self.out, config=CONFIG, target="other")
        self.assertEqual([pathlib.Path(p).name for p in report["briefs"]], ["brief - other.md"])

    def test_run_is_deterministic(self):
        first = brief.run([self.src], out_dir=self.out, config=CONFIG, today="2026-01-01")
        body_one = pathlib.Path(first["briefs"][0]).read_text()
        brief.run([self.src], out_dir=self.out, config=CONFIG, today="2026-01-01", force=True)
        self.assertEqual(pathlib.Path(first["briefs"][0]).read_text(), body_one)


class TestCoverage(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tf-cov-")
        self.root = pathlib.Path(self._tmp.name)
        self.src = self.root / "raw"
        self.briefs = self.root / "wiki"
        self.src.mkdir()
        self.briefs.mkdir()
        (self.src / "7:8:2026 transcript.txt").write_text("00:01 - Ana: hi")
        (self.src / "no brief.txt").write_text("00:01 - Ana: hi")

    def tearDown(self):
        self._tmp.cleanup()

    def test_colon_and_underscore_names_match(self):
        (self.briefs / "brief - 7_8_2026 transcript.md").write_text("x")
        reading = brief.coverage([self.src], [self.briefs], CONFIG)
        self.assertEqual(reading["total_sources"], 2)
        self.assertEqual(reading["with_briefs"], 1)
        self.assertEqual(reading["missing_briefs"], ["no brief"])

    def test_brief_in_a_second_directory_counts(self):
        other = self.root / "elsewhere"
        other.mkdir()
        (other / "brief - 7:8:2026 transcript.md").write_text("x")
        reading = brief.coverage([self.src], [self.briefs, other], CONFIG)
        self.assertEqual(reading["with_briefs"], 1)

    def test_hyphen_and_space_variants_match(self):
        (self.briefs / "brief - 7-8-2026-transcript.md").write_text("x")
        reading = brief.coverage([self.src], [self.briefs], CONFIG)
        self.assertEqual(reading["with_briefs"], 1)

    def test_aliases_change_the_display_name(self):
        config = dict(CONFIG, stem_aliases={"7:8:2026 transcript": "7:8:2026 Transcript"})
        reading = brief.coverage([self.src], [self.briefs], config)
        self.assertIn("7:8:2026 Transcript", reading["missing_briefs"])

    def test_brief_files_are_not_sources(self):
        (self.src / "brief - something.md").write_text("x")
        reading = brief.coverage([self.src], [self.briefs], CONFIG)
        self.assertEqual(reading["total_sources"], 2)


class TestCli(unittest.TestCase):
    def test_brief_command_writes_and_reports(self):
        from transcript_forge import cli
        import contextlib, io
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src = root / "raw"
            src.mkdir()
            (src / "call.txt").write_text(TEXT)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli.main(["brief", "--source", str(src), "--out", str(root / "out")])
            payload = json.loads(out.getvalue())
            self.assertEqual(rc, 0)
            self.assertEqual(len(payload["briefs"]), 1)
            self.assertTrue((root / "out" / "brief - call.md").exists())

    def test_coverage_command_reports_json(self):
        from transcript_forge import cli
        import contextlib, io
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            src = root / "raw"
            src.mkdir()
            (src / "call.txt").write_text("00:01 - Ana: hi")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli.main(["brief", "--source", str(src), "--coverage"])
            payload = json.loads(out.getvalue())
            self.assertEqual(rc, 0)
            self.assertEqual(payload["total_sources"], 1)
            self.assertEqual(payload["missing_briefs"], ["call"])


if __name__ == "__main__":
    unittest.main()
