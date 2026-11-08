"""Tests for the deterministic analysis stage."""

import json
import pathlib
import tempfile
import unittest

from transcript_forge import analyze as analyze_mod
from transcript_forge.analyze import (analyze, clean_segments, load_config, metaphors,
                                      propositions, sentiment_trajectory, speaker_dynamics,
                                      topics)
from transcript_forge.extract import parse


def transcript(*rows):
    return parse("\n".join("00:%02d - %s: %s" % (i, speaker, text)
                           for i, (speaker, text) in enumerate(rows)))


class TestTopics(unittest.TestCase):
    def test_substring_is_not_a_topic_hit(self):
        config = load_config()
        config["topic_clusters"] = {"art": ["art"]}
        result = topics(transcript(("Ana Ruiz", "This is a partial answer.")).segments, config)
        self.assertEqual(result["clusters"], {})

    def test_short_term_does_not_match_inside_a_word(self):
        config = load_config()
        config["topic_clusters"] = {"group": ["we"]}
        result = topics(transcript(("Ana Ruiz", "Were we going to review it?")).segments, config)
        self.assertEqual(result["clusters"], {"group": 1})

    def test_counts_every_occurrence(self):
        config = load_config()
        config["topic_clusters"] = {"money": ["budget"]}
        result = topics(transcript(("Ana Ruiz", "The budget is set. Budget again."),
                                   ("Ben Cho", "No budget change.")).segments, config)
        self.assertEqual(result["clusters"], {"money": 3})

    def test_multiword_term_matches_as_a_phrase(self):
        config = load_config()
        config["topic_clusters"] = {"risk": ["roll back"]}
        hit = topics(transcript(("Ana Ruiz", "We should roll back the deploy.")).segments, config)
        miss = topics(transcript(("Ana Ruiz", "We should rollback the deploy.")).segments, config)
        self.assertEqual(hit["clusters"], {"risk": 1})
        self.assertEqual(miss["clusters"], {})

    def test_top_passages_are_bounded(self):
        config = load_config()
        config["topic_clusters"] = {"money": ["budget"]}
        rows = [("Ana Ruiz", "budget line %d" % i) for i in range(6)]
        result = topics(transcript(*rows).segments, config, passages=3)
        self.assertEqual(len(result["top_passages"]["money"]), 3)


class TestPracticesAndMetaphors(unittest.TestCase):
    def test_practices_come_from_config(self):
        config = load_config()
        config["practices"] = [{"name": "retro", "pattern": r"\bretro(?:spective)?\b"}]
        result = analyze_mod.practices(transcript(("Ana Ruiz", "We ran a retrospective.")).segments,
                                       config)
        self.assertEqual(result[0]["practice"], "retro")
        self.assertEqual(result[0]["mentions"], 1)

    def test_practice_speakers_are_deduplicated(self):
        config = load_config()
        config["practices"] = [{"name": "retro", "pattern": r"\bretro\b"}]
        result = analyze_mod.practices(transcript(("Ana Ruiz", "retro"),
                                                  ("Ana Ruiz", "retro again"),
                                                  ("Ben Cho", "nothing here")).segments, config)
        self.assertEqual(result[0]["speakers"], ["Ana Ruiz"])
        self.assertEqual(result[0]["mentions"], 2)

    def test_metaphor_by_speaker_counts_passages_not_segments(self):
        rows = [("Ana Ruiz", "plain one"), ("Ana Ruiz", "plain two"),
                ("Ana Ruiz", "it feels like a wall"), ("Ben Cho", "like a wall")]
        result = metaphors(transcript(*rows).segments, load_config())
        self.assertEqual(result["by_speaker"], {"Ana Ruiz": 1, "Ben Cho": 1})

    def test_metaphor_passage_counted_once_per_type(self):
        rows = [("Ana Ruiz", "it feels like a wall, and it is like a door")]
        result = metaphors(transcript(*rows).segments, load_config())
        self.assertEqual(result["passages"], 1)
        self.assertEqual(result["by_type"], {"simile": 1, "seems-like": 1})

    def test_no_metaphors_reports_zero(self):
        result = metaphors(transcript(("Ana Ruiz", "The deploy finished at noon.")).segments,
                           load_config())
        self.assertEqual(result["passages"], 0)
        self.assertEqual(result["by_speaker"], {})


class TestSentiment(unittest.TestCase):
    def test_repeated_words_are_counted(self):
        result = sentiment_trajectory(transcript(("Ana Ruiz", "good good good")).segments,
                                      load_config())
        self.assertEqual(result["windows"][0]["positive"], 3)

    def test_punctuation_does_not_block_a_match(self):
        result = sentiment_trajectory(transcript(("Ana Ruiz", "good, clear, fine.")).segments,
                                      load_config())
        self.assertEqual(result["windows"][0]["positive"], 3)

    def test_balanced_window_is_zero(self):
        result = sentiment_trajectory(transcript(("Ana Ruiz", "good but blocked")).segments,
                                      load_config())
        self.assertEqual(result["windows"][0]["valence"], 0.0)

    def test_windows_respect_the_window_size(self):
        rows = [("Ana Ruiz", "good")] * 5
        result = sentiment_trajectory(transcript(*rows).segments, load_config(), window=2)
        self.assertEqual(len(result["windows"]), 3)
        self.assertEqual(result["windows"][-1]["segment_end"], 5)

    def test_direction_reports_a_trend(self):
        rows = [("Ana Ruiz", "blocked"), ("Ana Ruiz", "problem")] + \
               [("Ana Ruiz", "good"), ("Ana Ruiz", "clear")]
        result = sentiment_trajectory(transcript(*rows).segments, load_config(), window=2)
        self.assertEqual(result["direction"], "rising")


class TestPropositions(unittest.TestCase):
    def test_dedup_uses_the_whole_text_not_a_prefix(self):
        rows = [("Ana Ruiz", "I think the pilot should start on Monday and run for two weeks."),
                ("Ben Cho", "I think the pilot should start on Monday and be cancelled after it."),
                ("Priya Raman", "Noted.")]
        result = propositions(transcript(*rows).segments, load_config())
        self.assertEqual(result["total_found"], 2)

    def test_identical_claims_are_merged(self):
        rows = [("Ana Ruiz", "I think we should wait."), ("Ben Cho", "I think we should wait."),
                ("Priya Raman", "Agreed.")]
        result = propositions(transcript(*rows).segments, load_config())
        self.assertEqual(result["total_found"], 1)

    def test_truncation_is_reported(self):
        rows = [("Ana Ruiz", "I think claim number %d." % i) for i in range(5)]
        result = propositions(transcript(*rows).segments, load_config(), limit=3)
        self.assertTrue(result["truncated"])
        self.assertEqual(len(result["items"]), 3)
        self.assertEqual(result["total_found"], 5)

    def test_plain_statement_is_not_a_claim(self):
        result = propositions(transcript(("Ana Ruiz", "The deploy finished at noon.")).segments,
                              load_config())
        self.assertEqual(result["total_found"], 0)


class TestCleaning(unittest.TestCase):
    def test_noise_speakers_are_dropped(self):
        rows = [("Ana Ruiz", "real speech"), ("unknown", "junk"), ("Ben Cho", "other speech")]
        cleaned, counts, _ = clean_segments(transcript(*rows).segments, load_config())
        self.assertEqual(counts, {"Ana Ruiz": 1, "Ben Cho": 1})
        self.assertEqual(len(cleaned), 2)

    def test_suspect_labels_are_reported_not_deleted(self):
        rows = [("AB", "speech one"), ("ANA", "speech two"), ("Ana Ruiz", "speech three")]
        cleaned, counts, suspect = clean_segments(transcript(*rows).segments, load_config())
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(suspect, {"AB": 1, "ANA": 1})

    def test_aliases_are_applied(self):
        config = load_config()
        config["speaker_aliases"] = {"A. Ruiz": "Ana Ruiz"}
        rows = [("A. Ruiz", "hello there"), ("Ben Cho", "morning"), ("A. Ruiz", "again")]
        _, counts, _ = clean_segments(transcript(*rows).segments, config)
        self.assertEqual(counts, {"Ana Ruiz": 2, "Ben Cho": 1})

    def test_unlabelled_transcript_stays_unlabelled(self):
        text = parse("The pilot starts Monday.\n\nNobody owns the rollback yet.")
        cleaned, counts, _ = clean_segments(text.segments, load_config())
        self.assertEqual(counts, {"(unlabelled)": 2})
        self.assertEqual(text.speakers, [])


class TestConfig(unittest.TestCase):
    def test_unknown_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "config.json"
            path.write_text(json.dumps({"topic_clusters": {}, "colour": "blue"}))
            with self.assertRaises(ValueError):
                load_config(path)

    def test_file_merges_over_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "config.json"
            path.write_text(json.dumps({"topic_clusters": {"custom": ["widget"]}}))
            config = load_config(path)
            self.assertIn("custom", config["topic_clusters"])
            self.assertIn("planning", config["topic_clusters"])

    def test_invalid_practice_regex_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "config.json"
            path.write_text(json.dumps({"practices": [{"name": "bad", "pattern": "("}]}))
            with self.assertRaises(Exception):
                load_config(path)


class TestAnalyze(unittest.TestCase):
    def test_shape_is_stable(self):
        result = analyze(transcript(("Ana Ruiz", "We should roll back. It feels like a wall.")))
        for key in ("format", "raw_segments", "segments", "speaker_counts", "suspect_labels",
                    "speaker_dynamics", "topics", "practices", "metaphors", "sentiment",
                    "propositions"):
            self.assertIn(key, result)

    def test_dominant_speaker_by_turns(self):
        rows = [("Ana Ruiz", "a"), ("Ana Ruiz", "b"), ("Ben Cho", "c")]
        result = analyze(transcript(*rows))
        self.assertEqual(result["speaker_dynamics"]["dominant_speaker"], "Ana Ruiz")
        self.assertEqual(result["speaker_dynamics"]["turn_count"], 3)

    def test_empty_transcript_does_not_crash(self):
        result = analyze(parse(""))
        self.assertEqual(result["segments"], 0)
        self.assertEqual(result["speaker_dynamics"]["dominant_speaker"], None)
        self.assertEqual(result["topics"]["clusters"], {})

    def test_noise_removed_from_reported_counts(self):
        rows = [("Ana Ruiz", "real speech"), ("_", "junk"), ("Ben Cho", "more speech")]
        result = analyze(transcript(*rows))
        self.assertEqual(result["raw_segments"], 3)
        self.assertEqual(result["segments"], 2)


class TestCli(unittest.TestCase):
    def test_analyze_json_output(self):
        from transcript_forge.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            source = pathlib.Path(tmp) / "call.txt"
            source.write_text("00:00 - Ana Ruiz: We should roll back the deploy.\n"
                              "00:10 - Ben Cho: It feels like a wall.\n"
                              "00:20 - Ana Ruiz: Then we agree.\n", encoding="utf-8")
            out = pathlib.Path(tmp) / "analysis.json"
            self.assertEqual(main(["analyze", str(source), "--out", str(out), "--window", "1"]), 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["segments"], 3)
            self.assertEqual(data["speakers"], ["Ana Ruiz", "Ben Cho"])
            self.assertEqual(len(data["sentiment"]["windows"]), 3)


if __name__ == "__main__":
    unittest.main()
