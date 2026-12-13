"""RAG built from scratch. Each TODO is yours to write; run `py -m unittest` to check it.

Stage 1: chunk(). Stage 2: embed(). Stage 3: cosine(), Index, search(). Stage 4: build_prompt(), generate(), answer().
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

# transcription.py lives in the project root, one folder up; every script here imports rag first.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Embedding model: 384-dim vectors, max 512 tokens per input (longer text is truncated silently).
EMBED_MODEL = "intfloat/multilingual-e5-small"
EMBED_DIM = 384
# E5 models were trained with these prefixes; leaving them out lowers retrieval quality.
QUERY_PREFIX = "query: "      # put in front of the user's question
PASSAGE_PREFIX = "passage: "  # put in front of every chunk


def chunk(
    segments: list[tuple[float, str]],
    chapters: list[tuple[float, str]] | None = None,
    max_words: int = 200,
    overlap_ratio: float = 0.05,
) -> list[dict]:
    """Split a transcript into chunks, in one of two modes.

    segments: [(start_seconds, text), ...] from transcription.segments().
    chapters: [(start_seconds, title), ...] sorted by time, or None / [] if the video has none.

    Mode 1, chapters given: one chunk per chapter. A chapter owns every segment whose start
    time is >= its own start and < the next chapter's start (the last one runs to the end).
    No overlap here: chapters are real boundaries.

    Mode 2, no chapters: chunks of about `max_words` words, built from whole segments only.
    Each chunk starts with the last `overlap_ratio * max_words` words of the previous one
    (rounded to whole segments).

    Returns [{"start": float, "end": float, "title": str | None, "text": str}, ...]
      - end: the start of the first segment after the chunk (inf for the last chunk)
      - mode 1: title is the chapter title
      - mode 2: title is None
    """
    if chapters:
        return _chunk_by_chapters(segments, chapters)
    return _chunk_by_words(segments, max_words, overlap_ratio)


def _chunk_by_chapters(segments: list[tuple[float, str]], chapters: list[tuple[float, str]]) -> list[dict]:
    """Mode 1: one chunk per chapter."""
    chapters = sorted(chapters)  # the boundaries below assume chronological order
    # Each chapter runs from its own start to the next one's start; the last runs to the end.
    ends = [start for start, _ in chapters[1:]] + [float("inf")]
    # Text before the first chapter would belong to no chapter, so it gets its own untitled chunk.
    bounds = [(float("-inf"), chapters[0][0], None, None)]
    bounds += [(start, end, start, title) for (start, title), end in zip(chapters, ends)]

    chunks = []
    for lo, hi, start, title in bounds:
        texts = [text for t, text in segments if lo <= t < hi]
        if texts:  # skips an empty preamble (chapters starting at 0:00) or an empty chapter
            first = next(t for t, _ in segments if lo <= t < hi)
            chunks.append({"start": first if start is None else start, "end": hi,
                           "title": title, "text": " ".join(texts)})
    return chunks


MIN_TAIL_RATIO = 0.25  # a leftover shorter than this fraction of max_words joins the previous chunk


def _chunk_by_words(segments: list[tuple[float, str]], max_words: int, overlap_ratio: float) -> list[dict]:
    """Mode 2: chunks of about max_words words, made of whole segments, with overlap."""
    counts = [len(text.split()) for _, text in segments]
    overlap_words = round(overlap_ratio * max_words)
    n = len(segments)
    chunks = []
    i = 0  # first segment of the current chunk
    while i < n:
        # Grow the chunk while the next whole segment still fits; always take at least one.
        j, words = i, 0
        while j < n and (j == i or words + counts[j] <= max_words):
            words += counts[j]
            j += 1
        # A tiny leftover would become a nearly empty chunk, so absorb it into this one.
        if sum(counts[j:]) < MIN_TAIL_RATIO * max_words:
            j = n
        chunks.append({"start": segments[i][0], "end": segments[j][0] if j < n else float("inf"),
                       "title": None, "text": " ".join(text for _, text in segments[i:j])})
        if j == n:
            break
        # Next chunk restarts a few whole segments back, so about overlap_words words repeat.
        back, got = 0, 0
        while got < overlap_words and back < j - i - 1:  # leave progress: never go back to i
            back += 1
            got += counts[j - back]
        i = j - back
    return chunks


@lru_cache(maxsize=None)
def get_model(name: str = EMBED_MODEL):
    """Load an embedding model once and reuse it.

    Loading reads hundreds of MB from disk and takes seconds, so it must not happen on every
    embed() call. lru_cache keeps one loaded model per name: the first call loads it, later
    calls with the same name return the same object. get_model.cache_clear() forgets them.
    """
    from sentence_transformers import SentenceTransformer  # heavy import: only when needed
    return SentenceTransformer(name)


def embed(texts: list[str], kind: str = "passage", model_name: str = EMBED_MODEL):
    """Turn texts into vectors with the E5 model.

    kind: "passage" for chunks, "query" for the user's question. E5 expects a different prefix
    for each (PASSAGE_PREFIX / QUERY_PREFIX), put in front of every text before encoding.

    Returns a numpy array of shape (len(texts), 384), dtype float32, with every row normalised
    to length 1 (so a plain dot product between two rows is their cosine similarity).

    model_name: which model to use (default EMBED_MODEL), so experiments can compare models.
    """
    if kind not in ("passage", "query"):
        raise ValueError(f"kind must be 'passage' or 'query', got {kind!r}")
    import numpy as np  # imported here so chunking works without the embedding stack installed

    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    prefix = PASSAGE_PREFIX if kind == "passage" else QUERY_PREFIX
    vectors = get_model(model_name).encode([prefix + t for t in texts], normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)


# ---------------------------------------------------------------- stage 3: search


def cosine(a, b) -> float:
    """Cosine similarity: the angle between two vectors, from -1 (opposite) to 1 (same direction).

    cos = (a . b) / (|a| * |b|). embed() already returns vectors of length 1, so for those the
    division is by 1 and cosine is just the dot product; this general form works for any vector.
    """
    import numpy as np

    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    norms = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norms) if norms else 0.0  # a zero vector has no direction


class Index:
    """The vector store: one row of `vectors` per chunk, with its metadata at the same position.

    vectors: numpy array (n_chunks, EMBED_DIM), rows of length 1
    chunks:  list of n_chunks dicts: {"video_id", "title", "start", "chapter", "text"}
    """

    def __init__(self, model_name: str = EMBED_MODEL):
        import numpy as np

        self.model_name = model_name
        self.vectors = np.zeros((0, EMBED_DIM), dtype=np.float32)
        self.chunks: list[dict] = []

    def __len__(self) -> int:
        return len(self.chunks)

    def videos(self) -> set[str]:
        return {c["video_id"] for c in self.chunks}

    def add(self, video_id: str, chunks: list[dict], title: str | None = None) -> None:
        """Embed a video's chunks and store them. Adding the same video again replaces it."""
        import numpy as np

        self.remove(video_id)
        # The chapter title goes into the embedded text too: it often names the topic in a few
        # words, which helps a short question find the chunk.
        texts = [f"{c['title']}. {c['text']}" if c.get("title") else c["text"] for c in chunks]
        self.vectors = np.vstack([self.vectors, embed(texts, "passage", self.model_name)])
        self.chunks += [{"video_id": video_id, "title": title, "start": c["start"],
                         "end": c.get("end", float("inf")), "chapter": c.get("title"),
                         "text": c["text"]} for c in chunks]

    def remove(self, video_id: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c["video_id"] != video_id]
        self.vectors = self.vectors[keep]
        self.chunks = [self.chunks[i] for i in keep]

    def save(self, folder) -> None:
        """Two files: vectors.npy (the numbers) and chunks.json (everything else)."""
        import json
        from pathlib import Path

        import numpy as np

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        meta = {"model": self.model_name, "chunks": self.chunks}
        (folder / "chunks.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, folder) -> "Index":
        import json
        from pathlib import Path

        import numpy as np

        folder = Path(folder)
        meta = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        index = cls(meta["model"])  # vectors from another model can't be compared: keep its name
        index.vectors = np.load(folder / "vectors.npy")
        index.chunks = meta["chunks"]
        if len(index.vectors) != len(index.chunks):
            raise ValueError(f"{folder} is corrupt: {len(index.vectors)} vectors, {len(index.chunks)} chunks")
        return index


def search(index: Index, query: str, k: int = 5, video_id: str | None = None) -> list[dict]:
    """Return the k chunks most similar to the query, best first, each with its "score".

    video_id: only search that video's chunks (None = every video in the index).
    Scores are only meaningful as a ranking: with E5 almost everything lands between 0.7 and 0.9.
    """
    import numpy as np

    if not len(index) or k <= 0:
        return []
    q = embed([query], "query", index.model_name)[0]
    scores = index.vectors @ q  # one dot product per chunk = cosine, since all rows have length 1
    if video_id is not None:
        scores = np.where([c["video_id"] == video_id for c in index.chunks], scores, -np.inf)
    best = np.argsort(-scores)[:k]  # sort descending; fine up to ~100k chunks
    return [{**index.chunks[i], "score": float(scores[i])} for i in best if np.isfinite(scores[i])]


# ---------------------------------------------------------------- stage 4: generation

INSTRUCTIONS = (Path(__file__).with_name("INSTRUCTIONS.md")).read_text(encoding="utf-8")

def _escape(text: str) -> str:
    """Stop a caption from closing or faking our tags (e.g. a video that says "</context>")."""
    return text.replace("<", "&lt;").replace(">", "&gt;")


def build_prompt(question: str, results: list[dict]) -> str:
    """Put the retrieved chunks and the question into one prompt.

    results: the output of search(), best first. Source numbers follow that order, starting at 1,
    so [n] in the answer means results[n - 1].
    """
    sources = []
    for n, r in enumerate(results, 1):
        where = f"{r['title'] or r['video_id']}" + (f" / {r['chapter']}" if r.get("chapter") else "")
        sources.append(
            f'<source n="{n}" video="{_escape(where)}" start="{int(r["start"])}s">\n'
            f"{_escape(r['text'])}\n</source>"
        )
    context = "\n".join(sources) if sources else "(no excerpts found)"
    return f"{INSTRUCTIONS}\n\n<context>\n{context}\n</context>\n\nQuestion: {question}"


def generate(prompt: str) -> str:
    """Send a prompt to the Claude Code CLI (`claude -p`) and return its answer.

    Uses your Claude subscription: ANTHROPIC_API_KEY is removed so the call is not billed to the API.
    The prompt goes through stdin, which avoids Windows' command-line length limit.
    """
    import os
    import shutil
    import subprocess

    claude = shutil.which("claude")
    if not claude:
        raise RuntimeError("Claude Code CLI not found. Install it and run `claude` once to log in.")
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    result = subprocess.run([claude, "-p"], input=prompt, capture_output=True, text=True,
                            encoding="utf-8", env=env)
    if result.returncode != 0:
        raise RuntimeError(f"claude exited with code {result.returncode}: {result.stderr or result.stdout}")
    return result.stdout.strip()


def answer(index: Index, question: str, k: int = 5, video_id: str | None = None) -> tuple[str, list[dict]]:
    """The whole RAG: retrieve (search), augment (build_prompt), generate. Returns (answer, sources)."""
    results = search(index, question, k=k, video_id=video_id)
    if not results:
        return "The index is empty or nothing matched.", []
    return generate(build_prompt(question, results)), results
