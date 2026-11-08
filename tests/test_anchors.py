"""Tests for anchor indexes and the source-cap / staleness safeguards."""

import json
import pathlib
import tempfile
import unittest
from unittest import mock

from transcript_forge import distill
from transcript_forge.anchors import (anchor_gate, invalid_anchors, load_anchor_index,
                                      prompt_block, used_anchors)
from transcript_forge.frames import FRAMES

SOURCE = "00:00 - Ana Ruiz: The pilot starts Monday.\n00:10 - Ben Cho: I own the rollback.\n"


def body_for(frame="meeting", extra=""):
    return "\n".join(FRAMES[frame]["sections"]) + "\n" + extra


class FakeChat:
    """Stand-in for llm.chat: records calls, returns one complete body for both passes."""

    def __init__(self, body):
        self.body = body
        self.calls = []

    def __call__(self, base, key, model, system, user, **kwargs):
        self.calls.append({"system": system, "user": user})
        return self.body, {"finish_reason": "stop", "model": "test-model", "usage": {}}


class TestLoadIndex(unittest.TestCase):
    def _write(self, tmp, payload):
        path = pathlib.Path(tmp) / "anchors.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_list_form(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = load_anchor_index(self._write(tmp, [{"id": "ch01", "title": "Start"}]))
            self.assertEqual(index, [{"id": "ch01", "title": "Start"}])

    def test_dict_form(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = load_anchor_index(self._write(tmp, {"ch01": "Start"}))
            self.assertEqual(index, [{"id": "ch01", "title": "Start"}])

    def test_duplicate_ids_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_anchor_index(self._write(tmp, [{"id": "ch01"}, {"id": "ch01"}]))

    def test_empty_index_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_anchor_index(self._write(tmp, []))

    def test_entry_without_id_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_anchor_index(self._write(tmp, [{"title": "Start"}]))

    def test_wrong_shape_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                load_anchor_index(self._write(tmp, "ch01"))


class TestPromptBlock(unittest.TestCase):
    def test_lists_every_anchor(self):
        block = prompt_block([{"id": "ch01", "title": "Start"}, {"id": "ch02", "title": "Middle"}])
        self.assertIn("[[ch01]] Start", block)
        self.assertIn("[[ch02]] Middle", block)

    def test_is_bounded(self):
        many = [{"id": "ch%03d" % i, "title": "T"} for i in range(410)]
        block = prompt_block(many)
        self.assertIn("10 further anchors omitted", block)
        self.assertEqual(block.count("- [["), 400)


class TestGates(unittest.TestCase):
    def test_used_anchors_are_ordered_and_unique(self):
        artifact = "see [[ch02]] then [[ch01]] then [[ch02]]"
        self.assertEqual(used_anchors(artifact), ["ch02", "ch01"])

    def test_fabricated_anchor_is_reported(self):
        index = [{"id": "ch01", "title": "Start"}]
        self.assertEqual(invalid_anchors("placed in [[ch01]] and [[ch99]]", index), ["ch99"])

    def test_clean_gate(self):
        index = [{"id": "ch01", "title": "Start"}]
        reading = anchor_gate("placed in [[ch01]]", index)
        self.assertTrue(reading["clean"])
        self.assertTrue(reading["cited"])
        self.assertEqual(reading["used"], ["ch01"])

    def test_no_citations_is_not_a_failure(self):
        reading = anchor_gate("no anchors here", [{"id": "ch01", "title": "Start"}])
        self.assertTrue(reading["clean"])
        self.assertFalse(reading["cited"])


class TestReadSource(unittest.TestCase):
    def test_small_source_is_not_truncated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "s.txt"
            path.write_text(SOURCE, encoding="utf-8")
            read = distill.read_source(path, max_chars=10000)
            self.assertFalse(read["truncated"])
            self.assertEqual(read["chars"], len(SOURCE))
            self.assertEqual(read["text"], SOURCE)

    def test_large_source_is_capped_and_marked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "s.txt"
            path.write_text("x" * 500, encoding="utf-8")
            read = distill.read_source(path, max_chars=100)
            self.assertTrue(read["truncated"])
            self.assertEqual(read["chars"], 500)
            self.assertEqual(read["chars_read"], 100)
            self.assertIn("[SOURCE TRUNCATED", read["text"])

    def test_sha_tracks_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "s.txt"
            path.write_text("one", encoding="utf-8")
            first = distill.read_source(path)["sha"]
            path.write_text("two", encoding="utf-8")
            self.assertNotEqual(first, distill.read_source(path)["sha"])


class TestFrontmatter(unittest.TestCase):
    def test_reads_a_field(self):
        text = "---\ntype: distill-passA\nsource_sha: abc123\n---\n\nbody\n"
        self.assertEqual(distill.frontmatter_field(text, "source_sha"), "abc123")

    def test_absent_field_is_none(self):
        self.assertIsNone(distill.frontmatter_field("---\ntype: x\n---\n", "source_sha"))
        self.assertIsNone(distill.frontmatter_field("no frontmatter", "source_sha"))


class TestRunOne(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="tf-distill-")
        self.root = pathlib.Path(self._tmp.name)
        self.source = self.root / "call.txt"
        self.source.write_text(SOURCE, encoding="utf-8")
        self.out = self.root / "out"

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, body=None, **kwargs):
        stub = FakeChat(body or body_for())
        with mock.patch.object(distill, "chat", stub):
            result = distill.run_one(self.source, self.out, frame="meeting", base="http://x",
                                     key="k", model="m", **kwargs)
        return result, stub

    def test_skip_when_source_unchanged(self):
        first, _ = self._run()
        self.assertEqual(first["status"], "OK")
        second, stub = self._run()
        self.assertEqual(second["status"], "SKIP")
        self.assertEqual(stub.calls, [])

    def test_changed_source_backs_up_and_reruns(self):
        self._run()
        old_sha = distill.frontmatter_field(
            (self.out / "distill-passA.md").read_text(encoding="utf-8"), "source_sha")
        self.source.write_text(SOURCE + "00:20 - Ana Ruiz: One more line.\n", encoding="utf-8")
        result, stub = self._run()
        self.assertEqual(result["status"], "OK")
        self.assertIn("source changed", result["rerun_reason"])
        self.assertNotEqual(result["source_sha"], old_sha)
        backup = self.out / ("distill-passA.stale-%s.md" % old_sha)
        self.assertTrue(backup.exists())
        archived = backup.read_text(encoding="utf-8")
        self.assertIn("source_sha: %s" % old_sha, archived)
        self.assertIn("## Call Overview", archived)
        self.assertEqual(len(stub.calls), 2)

    def test_truncation_is_reported_and_recorded(self):
        result, _ = self._run(max_chars=40)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["source_chars_read"], 40)
        pass_a = (self.out / "distill-passA.md").read_text(encoding="utf-8")
        self.assertIn("truncated: true", pass_a)

    def test_fabricated_anchor_makes_the_run_incomplete(self):
        index = [{"id": "ch01", "title": "Start"}]
        result, _ = self._run(body=body_for(extra="cited [[ch01]] and [[ch77]]"), anchors=index)
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertEqual(result["passA"]["fabricated_anchors"], ["ch77"])

    def test_valid_anchor_passes(self):
        index = [{"id": "ch01", "title": "Start"}]
        result, _ = self._run(body=body_for(extra="cited [[ch01]]"), anchors=index)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["passA"]["fabricated_anchors"], [])

    def test_anchor_block_reaches_the_prompt(self):
        index = [{"id": "ch01", "title": "Start"}]
        _, stub = self._run(anchors=index)
        self.assertIn("[[ch01]] Start", stub.calls[0]["system"])

    def test_no_anchors_means_no_anchor_block(self):
        _, stub = self._run()
        self.assertNotIn("## Valid anchors", stub.calls[0]["system"])

    def test_missing_sections_still_incomplete(self):
        result, _ = self._run(body="## Call Overview\nonly one section")
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertIn("## Key Quotes", result["passA"]["missing_sections"])


class TestAnchorCli(unittest.TestCase):
    def test_gate_rejects_fabricated_anchor(self):
        from transcript_forge.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            index = pathlib.Path(tmp) / "anchors.json"
            index.write_text(json.dumps([{"id": "ch01", "title": "Start"}]), encoding="utf-8")
            artifact = pathlib.Path(tmp) / "a.md"
            artifact.write_text("placed in [[ch99]]", encoding="utf-8")
            self.assertEqual(main(["anchor-gate", str(artifact), str(index)]), 1)

    def test_gate_accepts_real_anchor(self):
        from transcript_forge.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            index = pathlib.Path(tmp) / "anchors.json"
            index.write_text(json.dumps({"ch01": "Start"}), encoding="utf-8")
            artifact = pathlib.Path(tmp) / "a.md"
            artifact.write_text("placed in [[ch01]]", encoding="utf-8")
            self.assertEqual(main(["anchor-gate", str(artifact), str(index)]), 0)


if __name__ == "__main__":
    unittest.main()
