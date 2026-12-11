import unittest

try:
    import numpy as np
    import sentence_transformers  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

from rag import embed


@unittest.skipUnless(HAVE_DEPS, "needs numpy and sentence-transformers (and downloads the model once)")
class EmbedTests(unittest.TestCase):
    def test_shape_and_dtype(self):
        v = embed(["olá mundo", "hello world", "terceira frase"])
        self.assertEqual(v.shape, (3, 384))
        self.assertEqual(v.dtype, np.float32)

    def test_rows_have_length_one(self):
        v = embed(["uma frase", "outra frase bem maior do que a primeira"])
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)

    def test_prefix_changes_the_vector(self):
        text = ["o espinafre tem ferro"]
        self.assertFalse(np.allclose(embed(text, "passage"), embed(text, "query")))

    def test_same_text_same_vector(self):
        np.testing.assert_allclose(embed(["igual"]), embed(["igual"]), atol=1e-6)

    def test_query_is_closest_to_the_relevant_passage(self):
        # Query-against-passages is what the RAG does. (Comparing two passages is a different,
        # symmetric task, where E5 wants "query: " on both sides: see explore_embeddings.py, section 5.)
        passages = embed(["O espinafre é rico em ferro.", "A bolsa de valores caiu hoje.",
                          "O Benfica ganhou o jogo de ontem."])
        scores = passages @ embed(["Qual a comida com mais ferro?"], "query")[0]
        self.assertEqual(int(scores.argmax()), 0)

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            embed(["x"], kind="document")

    def test_empty_list(self):
        self.assertEqual(embed([]).shape, (0, 384))


if __name__ == "__main__":
    unittest.main()
