import tempfile
import unittest

try:
    import numpy as np
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
try:
    import sentence_transformers  # noqa: F401
    HAVE_MODEL = True
except ImportError:
    HAVE_MODEL = False

from rag import Index, cosine, search


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class CosineTests(unittest.TestCase):
    def test_same_direction_is_one(self):
        self.assertAlmostEqual(cosine([1, 2, 3], [2, 4, 6]), 1.0, places=6)

    def test_perpendicular_is_zero(self):
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0, places=6)

    def test_opposite_is_minus_one(self):
        self.assertAlmostEqual(cosine([1, 1], [-1, -1]), -1.0, places=6)

    def test_length_does_not_matter(self):
        self.assertAlmostEqual(cosine([3, 4], [1, 0]), cosine([30, 40], [0.1, 0]), places=6)

    def test_zero_vector_gives_zero(self):
        self.assertEqual(cosine([0, 0], [1, 1]), 0.0)


def chunks(*texts):
    return [{"start": i * 60.0, "title": None, "text": t} for i, t in enumerate(texts)]


@unittest.skipUnless(HAVE_NUMPY and HAVE_MODEL, "needs numpy and sentence-transformers")
class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = Index()
        cls.index.add("food", chunks("O espinafre é rico em ferro e vitamina K.",
                                     "O salmão tem muito ómega 3, bom para o coração.",
                                     "A laranja é uma ótima fonte de vitamina C."), title="Tier list de vegetais")
        cls.index.add("football", chunks("O Benfica ganhou o jogo de ontem por dois a zero.",
                                         "O árbitro marcou um penálti no último minuto."), title="Resumo do jogo")

    def test_best_chunk_comes_first(self):
        top = search(self.index, "Que alimento tem mais ferro?", k=1)[0]
        self.assertIn("espinafre", top["text"])

    def test_results_are_sorted_and_carry_metadata(self):
        res = search(self.index, "vitaminas na fruta", k=5)
        self.assertEqual(len(res), 5)
        self.assertEqual([r["score"] for r in res], sorted((r["score"] for r in res), reverse=True))
        self.assertEqual(set(res[0]) >= {"video_id", "title", "start", "text", "score"}, True)

    def test_video_filter(self):
        res = search(self.index, "quem ganhou o jogo?", k=5, video_id="food")
        self.assertEqual({r["video_id"] for r in res}, {"food"})
        self.assertEqual(len(res), 3)  # only 3 chunks in that video, even though k=5

    def test_k_larger_than_index(self):
        self.assertEqual(len(search(self.index, "x", k=100)), 5)

    def test_empty_index(self):
        self.assertEqual(search(Index(), "x"), [])

    def test_adding_same_video_replaces_it(self):
        idx = Index()
        idx.add("v", chunks("a", "b"))
        idx.add("v", chunks("c"))
        self.assertEqual(len(idx), 1)
        self.assertEqual(idx.vectors.shape, (1, 384))

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            self.index.save(d)
            loaded = Index.load(d)
        self.assertEqual(loaded.chunks, self.index.chunks)
        np.testing.assert_allclose(loaded.vectors, self.index.vectors)
        self.assertEqual(search(loaded, "ferro", k=1)[0]["text"], search(self.index, "ferro", k=1)[0]["text"])


if __name__ == "__main__":
    unittest.main()
