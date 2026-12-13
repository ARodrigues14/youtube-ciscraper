r"""Look inside embeddings. Run it after embed() works:  .venv\Scripts\python.exe explore_embeddings.py

Each section is an experiment. Read the numbers and ask why they came out that way.
"""
from __future__ import annotations

import sys

import numpy as np

from rag import embed

sys.stdout.reconfigure(encoding="utf-8")

SENTENCES = [
    "O espinafre é rico em ferro.",             # 0  PT, nutrition
    "Spinach is a great source of iron.",       # 1  EN, same meaning as 0
    "Comer salmão faz bem ao coração.",         # 2  PT, nutrition, different food
    "A bolsa de valores caiu hoje.",            # 3  PT, unrelated topic
    "O Benfica ganhou o jogo de ontem.",        # 4  PT, unrelated topic
    "Qual a comida com mais ferro?",            # 5  a question about 0
]


def table(vectors: np.ndarray, labels: list[str]) -> None:
    sims = vectors @ vectors.T  # rows have length 1, so this is the cosine similarity
    print("      " + "".join(f"{i:6d}" for i in range(len(labels))))
    for i, row in enumerate(sims):
        print(f"{i:4d}  " + "".join(f"{x:6.2f}" for x in row) + f"   {labels[i]}")


print("== 1. The vectors ==")
v = embed(SENTENCES)
print(f"shape {v.shape}, dtype {v.dtype}")
print(f"first 8 numbers of sentence 0: {np.round(v[0][:8], 3)}")
print(f"length of each row: {np.round(np.linalg.norm(v, axis=1), 4)}")

print("\n== 2. Similarity between sentences (as passages) ==")
table(v, SENTENCES)
print("Check: is 0 closer to 1 (translation) than to 2 or 3 (other Portuguese sentences)? Surprised?")

print("\n== 3. Does the prefix matter? Question 5 against passages 0-4 ==")
passages = embed(SENTENCES[:5], "passage")
for label, q in [("with query: prefix   ", embed([SENTENCES[5]], "query")[0]),
                 ("as a passage (wrong) ", embed([SENTENCES[5]], "passage")[0])]:
    sims = passages @ q
    print(f"{label} best={int(sims.argmax())}  scores={np.round(sims, 3)}")

print("\n== 4. Truncation: does text past ~512 tokens change the vector? ==")
base = "O espinafre é rico em ferro e vitamina K. " * 60          # well over 512 tokens
extra = base + "A bolsa de valores caiu hoje e o Benfica ganhou o jogo."
a, b = embed([base])[0], embed([extra])[0]
print(f"similarity between the text and the same text plus an unrelated ending: {a @ b:.4f}")
print("If this is exactly 1.0000, the model never saw the ending.")

print("\n== 5. Comparing two texts of the same kind: which prefix? ==")
cats = ["o gato dorme no sofá", "the cat sleeps on the couch", "a bolsa caiu hoje"]
for kind in ("passage", "query"):
    v = embed(cats, kind)
    print(f"both as {kind:7s}: PT cat vs EN cat = {v[0] @ v[1]:.3f}   PT cat vs PT stock = {v[0] @ v[2]:.3f}")
print("E5 was trained with 'query:' on the question and 'passage:' on the documents. To compare")
print("two texts of the same kind (symmetric similarity), its authors say to use 'query:' on both.")
print("Scores also sit roughly between 0.7 and 1.0: read them as a ranking, not as a threshold.")
