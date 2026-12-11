import unittest

from evaluate import coverage, covers, first_hit_rank, hit_within_budget, mrr, parse_spans, recall_at_k

INF = float("inf")
R = [{"video_id": "a", "start": 0.0, "end": 60.0, "text": "w " * 100},
     {"video_id": "b", "start": 60.0, "end": 120.0, "text": "w " * 100},
     {"video_id": "a", "start": 60.0, "end": INF, "text": "w " * 100}]


class CoverageTests(unittest.TestCase):
    def test_span_fully_inside(self):
        self.assertEqual(coverage(R[0], (10, 20)), 1.0)

    def test_span_half_inside(self):
        self.assertEqual(coverage(R[0], (50, 70)), 0.5)

    def test_span_outside(self):
        self.assertEqual(coverage(R[0], (70, 80)), 0.0)

    def test_moment_inside_or_not(self):
        self.assertEqual(coverage(R[0], (30, 30)), 1.0)
        self.assertEqual(coverage(R[0], (60, 60)), 0.0)  # end is exclusive

    def test_touching_the_edge_is_not_enough(self):
        # the span 55-75 is only 25% inside chunk 0: with min_coverage 0.5 it is not a hit
        self.assertFalse(covers(R[0], "a", [(55, 75)], 0.5))
        self.assertTrue(covers(R[2], "a", [(55, 75)], 0.5))

    def test_wrong_video_never_covers(self):
        self.assertFalse(covers(R[0], "b", [(10, 20)], 0.5))

    def test_any_of_several_spans(self):
        self.assertTrue(covers(R[0], "a", [(200, 210), (10, 20)], 0.5))


class RankTests(unittest.TestCase):
    def test_first_hit_rank(self):
        self.assertEqual(first_hit_rank(R, "a", [(10, 20)], 0.5), 1)
        self.assertEqual(first_hit_rank(R, "a", [(70, 80)], 0.5), 3)  # rank 2 is the wrong video
        self.assertIsNone(first_hit_rank(R, "c", [(10, 20)], 0.5))

    def test_recall_at_k(self):
        ranks = [1, 3, None, 2]
        self.assertEqual(recall_at_k(ranks, 1), 0.25)
        self.assertEqual(recall_at_k(ranks, 3), 0.75)
        self.assertEqual(recall_at_k([], 3), 0.0)

    def test_mrr(self):
        self.assertAlmostEqual(mrr([1, 2, None, 4]), (1 + 0.5 + 0 + 0.25) / 4)
        self.assertEqual(mrr([]), 0.0)


class BudgetTests(unittest.TestCase):
    def test_answer_inside_budget(self):
        self.assertTrue(hit_within_budget(R, "a", [(70, 80)], 0.5, budget=300))   # 3 x 100 words fit

    def test_answer_beyond_budget(self):
        self.assertFalse(hit_within_budget(R, "a", [(70, 80)], 0.5, budget=250))  # only 2 chunks fit

    def test_first_result_always_counts(self):
        self.assertTrue(hit_within_budget(R, "a", [(10, 20)], 0.5, budget=10))


class ParseTests(unittest.TestCase):
    def test_one_span(self):
        self.assertEqual(parse_spans({"answer_span": ["1:00", "1:10"]}), [(60.0, 70.0)])

    def test_several_spans(self):
        q = {"answer_span": [["1:00", "1:10"], ["2:00", "2:05"]]}
        self.assertEqual(parse_spans(q), [(60.0, 70.0), (120.0, 125.0)])

    def test_old_answer_at_still_works(self):
        self.assertEqual(parse_spans({"answer_at": "1:00"}), [(60.0, 60.0)])
        self.assertEqual(parse_spans({"answer_at": ["1:00", "2:00"]}), [(60.0, 60.0), (120.0, 120.0)])

    def test_backwards_span_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_spans({"question": "q", "answer_span": ["2:00", "1:00"]})


if __name__ == "__main__":
    unittest.main()
