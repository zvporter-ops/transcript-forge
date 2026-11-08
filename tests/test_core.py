import unittest

from transcript_forge.extract import parse, quote_gate, speaker_stats
from transcript_forge.frames import FRAMES, auto_frame, validate_frame

TIMESTAMPED = """00:00 - Ana Ruiz: The pilot starts Monday.
00:12 - Ben Cho: I will send the checklist tonight.
00:30 - Ana Ruiz: Good. Nobody owns the rollback yet.
"""

COLON = """Ana Ruiz: The pilot starts Monday.
Ben Cho: I will send the checklist tonight.
Ana Ruiz: Good. Nobody owns the rollback yet.
"""

PLAIN = """The pilot starts Monday.

Nobody owns the rollback yet.
"""

SOURCE = 'Ana Ruiz: Good. Nobody owns the rollback yet.'


class TestParsing(unittest.TestCase):
    def test_timestamped(self):
        transcript = parse(TIMESTAMPED)
        self.assertEqual(transcript.format, "timestamped")
        self.assertEqual(len(transcript.segments), 3)
        self.assertEqual(transcript.segments[0].timestamp, "00:00")
        self.assertEqual(transcript.segments[0].speaker, "Ana Ruiz")
        self.assertEqual(transcript.speakers, ["Ana Ruiz", "Ben Cho"])

    def test_colon(self):
        transcript = parse(COLON)
        self.assertEqual(transcript.format, "colon")
        self.assertEqual(len(transcript.segments), 3)

    def test_plain_does_not_invent_speakers(self):
        transcript = parse(PLAIN)
        self.assertEqual(transcript.format, "plain")
        self.assertEqual(transcript.speakers, [])
        self.assertTrue(all(s.speaker is None for s in transcript.segments))

    def test_frontmatter_is_not_parsed_as_speech(self):
        body = "---\ntitle: x\n---\n" + COLON
        transcript = parse(body)
        self.assertEqual(len(transcript.segments), 3)
        self.assertNotIn("title", transcript.segments[0].text)

    def test_speaker_stats(self):
        stats = speaker_stats(parse(TIMESTAMPED))
        self.assertEqual(stats["Ana Ruiz"]["turns"], 2)
        self.assertEqual(stats["Ben Cho"]["turns"], 1)


class TestQuoteGate(unittest.TestCase):
    def test_real_quote_passes(self):
        artifact = 'She said "Nobody owns the rollback yet." and meant it.'
        self.assertEqual(quote_gate(artifact, SOURCE), [])

    def test_edge_punctuation_is_ignored(self):
        artifact = 'She said "Nobody owns the rollback yet," and meant it.'
        self.assertEqual(quote_gate(artifact, SOURCE), [])

    def test_fabricated_quote_fails(self):
        artifact = 'She said "Nobody owns the rollback budget" and meant it.'
        self.assertEqual(len(quote_gate(artifact, SOURCE)), 1)

    def test_paraphrase_in_quotes_fails(self):
        artifact = 'She said "the rollback has no owner" plainly.'
        self.assertEqual(len(quote_gate(artifact, SOURCE)), 1)


class TestFrames(unittest.TestCase):
    def test_every_frame_declares_reachable_headings(self):
        for name in FRAMES:
            self.assertEqual(validate_frame(name), [], f"{name} declares an unreachable heading")

    def test_auto_frame_routes_meeting_material(self):
        text = "We agreed the budget and the contract deadline. The client decision is to ship."
        self.assertEqual(auto_frame(text), "meeting")

    def test_auto_frame_routes_teaching_material(self):
        text = "In this lesson I will demonstrate the exercise. Students practise the drill."
        self.assertEqual(auto_frame(text), "teaching")


if __name__ == "__main__":
    unittest.main()
