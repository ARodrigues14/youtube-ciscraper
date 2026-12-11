import unittest
from rag import chunk

SEGS = [(i * 3.0, " ".join(f"w{i}_{j}" for j in range(10))) for i in range(40)]  # 40 segments x 10 words
CHAPTERS = [(0.0, "Intro"), (30.0, "Main"), (90.0, "Outro")]  # segments 0-9, 10-29, 30-39


class WordModeTests(unittest.TestCase):
    def test_chunks_are_close_to_max_words(self):
        for c in chunk(SEGS, max_words=100, overlap_ratio=0)[:-1]:
            self.assertGreaterEqual(len(c["text"].split()), 90)
            self.assertLessEqual(len(c["text"].split()), 110)

    def test_no_text_is_lost(self):
        joined = " ".join(c["text"] for c in chunk(SEGS, max_words=100, overlap_ratio=0.2))
        for _, text in SEGS:
            self.assertIn(text, joined)

    def test_start_is_first_segment_time(self):
        self.assertEqual(chunk(SEGS, max_words=100, overlap_ratio=0)[0]["start"], 0.0)

    def test_title_is_none(self):
        self.assertIsNone(chunk(SEGS, max_words=100)[0]["title"])

    def test_overlap_repeats_text(self):
        a, b = chunk(SEGS, max_words=100, overlap_ratio=0.2)[:2]
        self.assertTrue(set(a["text"].split()[-20:]) & set(b["text"].split()[:30]))

    def test_no_overlap_means_no_repeat(self):
        a, b = chunk(SEGS, max_words=100, overlap_ratio=0)[:2]
        self.assertFalse(set(a["text"].split()) & set(b["text"].split()))

    def test_empty_chapters_list_uses_word_mode(self):
        self.assertEqual(chunk(SEGS, chapters=[], max_words=100), chunk(SEGS, max_words=100))


class ChapterModeTests(unittest.TestCase):
    def test_one_chunk_per_chapter(self):
        self.assertEqual(len(chunk(SEGS, chapters=CHAPTERS)), 3)

    def test_titles_and_starts(self):
        cs = chunk(SEGS, chapters=CHAPTERS)
        self.assertEqual([c["title"] for c in cs], ["Intro", "Main", "Outro"])
        self.assertEqual([c["start"] for c in cs], [0.0, 30.0, 90.0])

    def test_chapter_contains_exactly_its_segments(self):
        cs = chunk(SEGS, chapters=CHAPTERS)
        self.assertEqual(len(cs[0]["text"].split()), 100)   # segments 0-9
        self.assertEqual(len(cs[1]["text"].split()), 200)   # segments 10-29
        self.assertEqual(len(cs[2]["text"].split()), 100)   # segments 30-39
        self.assertIn("w10_0", cs[1]["text"])
        self.assertNotIn("w10_0", cs[0]["text"])

    def test_no_overlap_between_chapters(self):
        a, b, _ = chunk(SEGS, chapters=CHAPTERS)
        self.assertFalse(set(a["text"].split()) & set(b["text"].split()))

    def test_text_before_first_chapter_is_not_lost(self):
        # Chapters often start at 0:00, but not always. Decide and document what you do here.
        late = [(30.0, "Main")]
        joined = " ".join(c["text"] for c in chunk(SEGS, chapters=late))
        self.assertIn("w0_0", joined)


if __name__ == "__main__":
    unittest.main()
