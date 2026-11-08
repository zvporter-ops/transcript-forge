"""Citation verification: parsing, pairing, speaker attribution, source resolution, findings."""

import json
import pathlib
import tempfile
import unittest

from transcript_forge import citations as cit

SOURCE = """00:00 - Ana: The ladder is not a ladder at all.
00:04 - Ben: Right, it is a set of states.
00:09 - Ana: You climb by choice, not by rank.
00:14 - Ben: And the top is not a place you stay.
"""

BOLD_SOURCE = """**Ana:** The ladder is not a ladder at all.
**Ben:** Right, it is a set of states.
"""

OWN_LINE_SOURCE = """Ana
  The ladder is not a ladder at all.
  And it keeps going.
Ben
  Right, it is a set of states.
"""


def write(tmp, name, body):
    path = pathlib.Path(tmp) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


class TestConfig(unittest.TestCase):
    def test_defaults(self):
        config = cit.load_config()
        self.assertEqual(config["source_keys"], ["Source", "Transcript"])
        self.assertEqual(config["section_labels"], [])
        self.assertEqual(config["window"], 2)

    def test_unknown_key_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, "c.json", json.dumps({"nope": 1}))
            with self.assertRaises(cit.CitationConfigError):
                cit.load_config(path)

    def test_bad_type_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, "c.json", json.dumps({"source_keys": "Source"}))
            with self.assertRaises(cit.CitationConfigError):
                cit.load_config(path)

    def test_bad_window_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, "c.json", json.dumps({"window": -1}))
            with self.assertRaises(cit.CitationConfigError):
                cit.load_config(path)

    def test_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, "c.json", json.dumps({"source_keys": ["From"], "window": 4}))
            config = cit.load_config(path)
            self.assertEqual(config["source_keys"], ["From"])
            self.assertEqual(config["window"], 4)


class TestParsing(unittest.TestCase):
    def test_norm_unifies_quotes_and_space(self):
        self.assertEqual(cit.norm("  He said \u201cYes\u201d  now  "), 'he said "yes" now')

    def test_fragments_split_on_ellipsis(self):
        self.assertEqual(cit.fragments("first fragment here ... second fragment here"),
                         ["first fragment here", "second fragment here"])

    def test_fragments_drop_short_pieces(self):
        self.assertEqual(cit.fragments("long enough piece ... no"), ["long enough piece"])

    def test_parse_cite_forms(self):
        for line in ("[L12]", "[L12-L15]", "[L12-15]", "line 12", "lines 12-15",
                     "see L12", "l.12"):
            cites = cit.parse_cites(line)
            self.assertEqual(len(cites), 1, line)
            self.assertEqual(cites[0][2], 12, line)

    def test_range_is_normalised(self):
        self.assertEqual(cit.parse_cites("[L15-L12]")[0][2:], (12, 15))

    def test_no_cites(self):
        self.assertEqual(cit.parse_cites("nothing here"), [])

    def test_quote_takes_the_nearest_following_cite(self):
        pairs, unpaired = cit.quotes_with_cites('"a quoted phrase" [L12] [L40]')
        self.assertEqual(pairs[0][2], [(12, 12)])
        self.assertEqual(unpaired, [])

    def test_quote_takes_a_preceding_cite(self):
        pairs, _ = cit.quotes_with_cites('[L7] "a quoted phrase"')
        self.assertEqual(pairs[0][2], [(7, 7)])

    def test_far_quote_is_unpaired_not_matched_to_every_cite(self):
        pairs, unpaired = cit.quotes_with_cites('"a quoted phrase"' + " " * 60 + "[L12] [L40]")
        self.assertEqual(pairs, [])
        self.assertEqual(unpaired, ["a quoted phrase"])


class TestSpeaker(unittest.TestCase):
    def test_inline_label(self):
        self.assertEqual(cit.speaker_of(SOURCE.splitlines(), 0), "Ana")

    def test_bold_label_is_read(self):
        self.assertEqual(cit.speaker_of(BOLD_SOURCE.splitlines(), 0), "Ana")
        self.assertEqual(cit.speaker_of(BOLD_SOURCE.splitlines(), 1), "Ben")

    def test_label_only_line_above_indented_text(self):
        lines = OWN_LINE_SOURCE.splitlines()
        self.assertEqual(cit.speaker_of(lines, 1), "Ana")
        self.assertEqual(cit.speaker_of(lines, 2), "Ana")
        self.assertEqual(cit.speaker_of(lines, 4), "Ben")

    def test_section_labels_are_skipped(self):
        lines = ["Key Themes", "  the ladder is a state model"]
        self.assertEqual(cit.speaker_of(lines, 1, section_labels={"Key Themes"}), None)

    def test_unlabelled_line(self):
        self.assertEqual(cit.speaker_of(["plain text with no label"], 0), None)


class TestUnattributable(unittest.TestCase):
    def test_lone_underscore_before_a_quote(self):
        self.assertTrue(cit.under_assigns_person('_: "the ladder is a ladder"'))

    def test_underscore_plus_name(self):
        self.assertTrue(cit.under_assigns_person('_ Ana: "the ladder is a ladder"'))

    def test_snake_case_name_token(self):
        self.assertTrue(cit.under_assigns_person('Ana_Marie: "the ladder is a ladder"'))

    def test_plain_text_underscore_is_not_a_label(self):
        self.assertFalse(cit.under_assigns_person("the variable some_var is used here"))

    def test_normal_label_is_clean(self):
        self.assertFalse(cit.under_assigns_person('Ana: "the ladder is a ladder"'))


class TestVerify(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tf-cite-")
        self.tmp = self._tmp.name
        write(self.tmp, "source.txt", SOURCE)

    def tearDown(self):
        self._tmp.cleanup()

    def _doc(self, body, name="analysis.md"):
        return write(self.tmp, name, body)

    def _kinds(self, result):
        return [finding["kind"] for finding in result["findings"]]

    def test_clean_document_passes(self):
        doc = self._doc("""# Analysis

Source: source.txt

Ana: "the ladder is not a ladder at all" [L1]

## Verification trail

- L1 checked.
""")
        result = cit.verify_file(doc)
        self.assertTrue(result["ok"], result["findings"])
        self.assertEqual(result["pairs_checked"], 1)

    def test_quote_not_found(self):
        doc = self._doc("""# Analysis

Source: source.txt

Ana: "the ladder is a staircase" [L1]

## Verification trail
""")
        result = cit.verify_file(doc)
        self.assertIn("QUOTE-NOT-FOUND", self._kinds(result))

    def test_quote_dislocated(self):
        doc = self._doc("""# Analysis

Source: source.txt

Ana: "and the top is not a place you stay" [L1]

## Verification trail
""")
        result = cit.verify_file(doc)
        self.assertIn("QUOTE-DISLOCATED", self._kinds(result))
        self.assertIn("L4", result["findings"][0]["detail"])

    def test_wrong_attribution(self):
        doc = self._doc("""# Analysis

Source: source.txt

Ben: "the ladder is not a ladder at all" [L1]

## Verification trail
""")
        result = cit.verify_file(doc)
        self.assertIn("WRONG-ATTRIBUTION", self._kinds(result))

    def test_bold_source_label_attribution(self):
        write(self.tmp, "bold.txt", BOLD_SOURCE)
        doc = self._doc("""# Analysis

Source: bold.txt

Ana: "the ladder is not a ladder at all" [L1]

## Verification trail
""")
        self.assertTrue(cit.verify_file(doc)["ok"])

    def test_missing_source_header(self):
        doc = self._doc("""# Analysis

Ana: "the ladder is not a ladder at all" [L1]
""")
        result = cit.verify_file(doc)
        self.assertEqual(self._kinds(result), ["MISSING-SOURCE-HEADER"])
        self.assertIsNone(result["source"])

    def test_prose_source_resolves_and_is_reported(self):
        doc = self._doc("""# Analysis

The transcript lives at `raw/source.txt` for reference.

Ana: "the ladder is not a ladder at all" [L1]

## Verification trail
""")
        write(self.tmp, "raw/source.txt", SOURCE)
        result = cit.verify_file(doc)
        self.assertIsNotNone(result["source"])
        self.assertIn("MISSING-SOURCE-HEADER", self._kinds(result))
        self.assertNotIn("QUOTE-NOT-FOUND", self._kinds(result))

    def test_search_roots_resolve_a_source_elsewhere(self):
        elsewhere = pathlib.Path(self.tmp) / "elsewhere"
        write(str(elsewhere), "far.txt", SOURCE)
        doc = self._doc("""# Analysis

Source: far.txt

Ana: "the ladder is not a ladder at all" [L1]

## Verification trail
""")
        config = cit.load_config()
        config["search_roots"] = [str(elsewhere)]
        result = cit.verify_file(doc, config)
        self.assertIsNotNone(result["source"])
        self.assertTrue(result["ok"], result["findings"])

    def test_no_trail(self):
        doc = self._doc("""# Analysis

Source: source.txt

Ana: "the ladder is not a ladder at all" [L1]
""")
        self.assertIn("NO-TRAIL", self._kinds(cit.verify_file(doc)))

    def test_ellipsis_fragments_verify(self):
        doc = self._doc("""# Analysis

Source: source.txt

Ana: "the ladder is not a ladder at all ... you climb by choice, not by rank" [L1-L3]

## Verification trail
""")
        result = cit.verify_file(doc)
        self.assertTrue(result["ok"], result["findings"])

    def test_uncited_quote(self):
        doc = self._doc("""# Analysis

Source: source.txt

Ana: "the ladder is not a ladder at all" and later "you climb by choice, not by rank" [L1]

## Verification trail
""")
        result = cit.verify_file(doc)
        self.assertIn("UNCITED-QUOTE", self._kinds(result))

    def test_unattributable_used(self):
        doc = self._doc("""# Analysis

Source: source.txt

_: "the ladder is not a ladder at all" [L1]

## Verification trail
""")
        self.assertIn("UNATTRIBUTABLE-USED", self._kinds(cit.verify_file(doc)))

    def test_out_of_range_cite(self):
        doc = self._doc("""# Analysis

Source: source.txt

Ana: "the ladder is not a ladder at all" [L900]

## Verification trail
""")
        result = cit.verify_file(doc)
        self.assertIn("QUOTE-NOT-FOUND", self._kinds(result))
        self.assertIn("only 4 lines", result["findings"][0]["detail"])

    def test_findings_are_structured(self):
        doc = self._doc("""# Analysis

Source: source.txt

Ben: "the ladder is not a ladder at all" [L1]
""")
        result = cit.verify_file(doc)
        for finding in result["findings"]:
            self.assertEqual(set(finding), {"kind", "line", "detail"})

    def test_verify_files_counts(self):
        clean = self._doc("""# A

Source: source.txt

Ana: "the ladder is not a ladder at all" [L1]

## Verification trail
""", name="clean.md")
        broken = self._doc("""# B

Source: source.txt

Ben: "the ladder is not a ladder at all" [L1]
""", name="broken.md")
        report = cit.verify_files([clean, broken])
        self.assertEqual(report["files_failed"], 1)
        self.assertEqual(report["counts"]["WRONG-ATTRIBUTION"], 1)
        self.assertEqual(report["counts"]["NO-TRAIL"], 1)
        self.assertEqual(report["total_findings"], 2)

    def test_source_keys_are_configurable(self):
        doc = self._doc("""# Analysis

From: source.txt

Ana: "the ladder is not a ladder at all" [L1]

## Verification trail
""")
        config = cit.load_config()
        config["source_keys"] = ["From"]
        self.assertTrue(cit.verify_file(doc, config)["ok"])


class TestCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tf-cite-cli-")
        self.tmp = self._tmp.name
        write(self.tmp, "source.txt", SOURCE)
        self.doc = write(self.tmp, "analysis.md", """# Analysis

Source: source.txt

Ana: "the ladder is not a ladder at all" [L1]

## Verification trail
""")

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, argv):
        import contextlib, io
        from transcript_forge import cli
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_clean_exits_zero(self):
        rc, out, _ = self._run(["citecheck", str(self.doc)])
        self.assertEqual(rc, 0)
        self.assertIn("PASS", out)

    def test_findings_exit_one(self):
        broken = write(self.tmp, "broken.md", """# Analysis

Source: source.txt

Ben: "the ladder is not a ladder at all" [L1]
""")
        rc, out, _ = self._run(["citecheck", str(broken)])
        self.assertEqual(rc, 1)
        self.assertIn("WRONG-ATTRIBUTION", out)

    def test_json_output(self):
        rc, out, _ = self._run(["citecheck", str(self.doc), "--json"])
        payload = json.loads(out)
        self.assertEqual(rc, 0)
        self.assertEqual(payload["files"][0]["pairs_checked"], 1)

    def test_bad_config_exits_two(self):
        bad = write(self.tmp, "bad.json", json.dumps({"nonsense": True}))
        rc, _, err = self._run(["citecheck", str(self.doc), "--config", str(bad)])
        self.assertEqual(rc, 2)
        self.assertIn("config error", err)

    def test_example_fixture_passes(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        rc, out, _ = self._run(["citecheck", str(root / "examples/citation-check.md")])
        self.assertEqual(rc, 0, out)
        self.assertIn("3 pair(s)", out)


if __name__ == "__main__":
    unittest.main()
