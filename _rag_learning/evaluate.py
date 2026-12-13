r"""Measure retrieval quality with your own questions, and compare chunking settings.

    .venv\Scripts\python.exe _rag_learning\evaluate.py _rag_learning\eval\questions.json
    .venv\Scripts\python.exe _rag_learning\evaluate.py _rag_learning\eval\questions.json --max-words 100 200 300 --overlap 0 0.05 0.2
    .venv\Scripts\python.exe _rag_learning\evaluate.py _rag_learning\eval\questions.json --details --show-chunks 3

QUESTIONS FILE: a JSON list of
    {"video": "<YouTube link or 11-char id>", "question": "...", "answer_span": ["8:50", "8:58"]}
answer_span is where the answer is said, from its first to its last word ("m:ss", "h:mm:ss" or seconds).
If it is said in several places, give a list of spans: [["2:10", "2:20"], ["7:45", "7:52"]].
The older "answer_at": "5:12" (a single moment) still works, but a span measures more fairly.

CORPUS: every video listed in eval\corpus.txt (one link per line) is indexed too, with or without
questions, so the right chunk has to beat chunks from other videos, as it would for a real user.

A chunk ANSWERS a question when it is from the right video and contains at least --min-coverage
(default 50%) of one of the answer spans. A chunk that only touches the edge of the answer does not count.

Two kinds of score:
  recall@k, MRR   by rank: is the answer in the top k chunks?
  hit@Nw          by budget: is the answer in the first N WORDS of results? This is the fair way to
                  compare chunk sizes: with big chunks, k=5 hands the LLM far more text than with small
                  ones. rand@Nw is the same score for a random ranking: the floor any setting must beat.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

from inspect_chunks import clock, parse_time
from rag import Index, chunk, search

ROOT = Path(__file__).parent
SEGMENTS_DIR = ROOT / ".rag" / "segments"   # captions cached here so YouTube is asked only once
CORPUS_FILE = ROOT / "eval" / "corpus.txt"
RESULTS_CSV = ROOT / "eval" / "results.csv"
KS = (1, 3, 5)              # recall is reported at these cut-offs
K_MAX = 10                  # MRR looks this deep; a hit below rank 10 counts as a miss
BUDGETS = (300, 1000)       # words of context handed to the LLM, for hit@Nw
RANDOM_TRIALS = 200         # shuffles used to estimate the random baseline


# ------------------------------------------------------------------ metrics (pure functions)

def coverage(result: dict, span: tuple[float, float]) -> float:
    """Fraction of the answer span [a, b] that lies inside the chunk [start, end)."""
    a, b = span
    start, end = result["start"], result["end"]
    if b <= a:  # a single moment (old answer_at): either inside the chunk or not
        return 1.0 if start <= a < end else 0.0
    return max(0.0, min(b, end) - max(a, start)) / (b - a)


def covers(result: dict, video: str, spans: list[tuple[float, float]], min_coverage: float) -> bool:
    """Is this chunk from the right video, holding enough of at least one answer span?"""
    return result["video_id"] == video and any(coverage(result, s) >= min_coverage for s in spans)


def first_hit_rank(results: list[dict], video: str, spans: list, min_coverage: float) -> int | None:
    """1-based rank of the first result that answers the question, or None if none does."""
    return next((r for r, res in enumerate(results, 1) if covers(res, video, spans, min_coverage)), None)


def hit_within_budget(results: list[dict], video: str, spans: list, min_coverage: float, budget: int) -> bool:
    """Is the answer among the results that fit in the first `budget` words? The first result always
    counts, even if it alone is longer than the budget."""
    used = 0
    for res in results:
        if used and used + len(res["text"].split()) > budget:
            return False
        if covers(res, video, spans, min_coverage):
            return True
        used += len(res["text"].split())
    return False


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Share of questions whose answer appears somewhere in the top k."""
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mrr(ranks: list[int | None]) -> float:
    """Mean Reciprocal Rank: average of 1/rank (0 for a miss). Rewards hits near the top."""
    return sum(1 / r for r in ranks if r is not None) / len(ranks) if ranks else 0.0


# ------------------------------------------------------------------ data

def to_video_id(text: str) -> str:
    from transcription import video_id

    return text if len(text) == 11 and "/" not in text else video_id(text)


def parse_spans(q: dict) -> list[tuple[float, float]]:
    """Read answer_span (one span or a list of spans) or the older answer_at (moments)."""
    if "answer_span" in q:
        raw = q["answer_span"]
        spans = raw if raw and isinstance(raw[0], list) else [raw]
        out = [(parse_time(str(a)), parse_time(str(b))) for a, b in spans]
        for a, b in out:
            if b < a:
                raise ValueError(f"answer_span ends before it starts in: {q['question']}")
        return out
    raw = q["answer_at"] if isinstance(q["answer_at"], list) else [q["answer_at"]]
    return [(parse_time(str(t)), parse_time(str(t))) for t in raw]


def load_questions(path: Path) -> tuple[list[dict], list[dict]]:
    """Return (answerable, unanswerable). Questions marked "answerable": false have no span to find,
    so they can't be scored on retrieval; they are kept apart to test generation (does it refuse?)."""
    questions = json.loads(path.read_text(encoding="utf-8"))
    answerable, unanswerable = [], []
    for q in questions:
        q["video_id"] = to_video_id(q["video"])
        if q.get("answerable", True) is False:
            unanswerable.append(q)
            continue
        if "answer_span" not in q and "answer_at" not in q:
            raise ValueError(f'No answer_span (or "answerable": false) in: {q["question"]}')
        q["spans"] = parse_spans(q)
        answerable.append(q)
    return answerable, unanswerable


def load_corpus(path: Path) -> list[str]:
    if not path.exists():
        return []
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [to_video_id(line) for line in lines if line and not line.startswith("#")]


def cached_segments(vid: str) -> list[tuple[float, str]]:
    path = SEGMENTS_DIR / f"{vid}.json"
    if not path.exists():
        from transcription import segments

        print(f"  downloading captions for {vid}...")
        SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(segments(f"https://youtu.be/{vid}"), ensure_ascii=False), encoding="utf-8")
    return [tuple(s) for s in json.loads(path.read_text(encoding="utf-8"))]


def short_hash(*texts: str) -> str:
    """Fingerprint of the inputs, so rows in results.csv from different question sets aren't mixed up."""
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:8]


# ------------------------------------------------------------------ one configuration

def random_baseline(questions: list[dict], chunks: list[dict], min_coverage: float, budget: int) -> float:
    """Average hit@budget when the chunks are returned in a random order."""
    rng = random.Random(0)  # fixed seed: the same baseline on every run
    order = list(chunks)
    hits = 0
    for _ in range(RANDOM_TRIALS):
        for q in questions:
            rng.shuffle(order)
            hits += hit_within_budget(order, q["video_id"], q["spans"], min_coverage, budget)
    return hits / (RANDOM_TRIALS * len(questions))


def evaluate(questions: list[dict], segs: dict, max_words: int, overlap: float, min_coverage: float) -> dict:
    index = Index()
    for vid, s in segs.items():
        index.add(vid, chunk(s, max_words=max_words, overlap_ratio=overlap))
    # Rank every chunk, not just the top 10, so the word budgets can reach as deep as they need.
    results = [search(index, q["question"], k=len(index)) for q in questions]
    ranks = [first_hit_rank(r[:K_MAX], q["video_id"], q["spans"], min_coverage) for r, q in zip(results, questions)]
    words = [len(c["text"].split()) for c in index.chunks]
    row = {"max_words": max_words, "overlap": overlap, "chunks": len(index),
           "avg_words": round(sum(words) / len(words)) if words else 0,
           **{f"recall@{k}": round(recall_at_k(ranks, k), 3) for k in KS},
           "mrr": round(mrr(ranks), 3)}
    for b in BUDGETS:
        hits = [hit_within_budget(r, q["video_id"], q["spans"], min_coverage, b) for r, q in zip(results, questions)]
        row[f"hit@{b}w"] = round(sum(hits) / len(hits), 3)
        row[f"rand@{b}w"] = round(random_baseline(questions, index.chunks, min_coverage, b), 3)
    return {**row, "ranks": ranks, "results": results}


def show_chunks(results: list[dict], q: dict, min_coverage: float, n: int) -> None:
    """Print the top n retrieved chunks of one question; * marks a chunk that answers it."""
    for rank, r in enumerate(results[:n], 1):
        best = max(coverage(r, s) for s in q["spans"]) if r["video_id"] == q["video_id"] else 0.0
        mark = "*" if best >= min_coverage else " "
        end = "end" if r["end"] == float("inf") else clock(r["end"])
        text = " ".join(r["text"].split())
        print(f"         {mark} [{rank}] {r['score']:.3f}  {r['video_id']} {clock(r['start'])}-{end}"
              f"  covers {best:4.0%}  {text[:110]}...")


def write_csv(rows: list[dict], header: list[str], meta: list) -> None:
    full_header = ["date", "questions_file", "questions_hash", "corpus_hash", "n_questions", "n_videos",
                   "min_coverage", *header]
    if RESULTS_CSV.exists():
        with RESULTS_CSV.open(encoding="utf-8") as f:
            old_header = next(csv.reader(f), None)
        if old_header != full_header:  # columns changed: keep old rows in their own file
            old = RESULTS_CSV.with_name(f"results_old_{datetime.now():%Y%m%d_%H%M%S}.csv")
            RESULTS_CSV.rename(old)
            print(f"results.csv had different columns; moved it to {old.name}")
    new = not RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(full_header)
        for row in rows:
            w.writerow([f"{datetime.now():%Y-%m-%d %H:%M}", *meta, *(row[h] for h in header)])
    print(f"\nAppended to {RESULTS_CSV}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("questions", type=Path)
    parser.add_argument("--max-words", type=int, nargs="+", default=[200])
    parser.add_argument("--overlap", type=float, nargs="+", default=[0.05])
    parser.add_argument("--min-coverage", type=float, default=0.5,
                        help="share of the answer span a chunk must contain to count (0-1)")
    parser.add_argument("--corpus", type=Path, default=CORPUS_FILE, help="extra videos to index, one link per line")
    parser.add_argument("--details", action="store_true", help="print each question's rank per setting")
    parser.add_argument("--show-chunks", type=int, default=0, metavar="N",
                        help="with --details: also print the top N retrieved chunks of each question")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    questions, unanswerable = load_questions(args.questions)
    if unanswerable:
        print(f"{len(unanswerable)} question(s) marked unanswerable: left out of the retrieval scores.")
    if any("answer_at" in q and "answer_span" not in q for q in questions):
        print("Note: some questions use answer_at (a moment). Prefer answer_span: it measures more fairly.")
    if not questions:
        sys.exit("No answerable questions to score.")
    video_ids = list(dict.fromkeys([q["video_id"] for q in questions] + load_corpus(args.corpus)))
    segs = {vid: cached_segments(vid) for vid in video_ids}
    with_questions = len({q["video_id"] for q in questions})
    print(f"{len(questions)} questions on {with_questions} videos; "
          f"index has {len(segs)} videos ({len(segs) - with_questions} without questions)\n")

    header = ["max_words", "overlap", "chunks", "avg_words", *(f"recall@{k}" for k in KS), "mrr",
              *(f"{kind}@{b}w" for b in BUDGETS for kind in ("hit", "rand"))]
    print("  ".join(f"{h:>9}" for h in header))
    rows = []
    for max_words, overlap in product(args.max_words, args.overlap):
        row = evaluate(questions, segs, max_words, overlap, args.min_coverage)
        rows.append(row)
        print("  ".join(f"{row[h]:>9}" for h in header))
        if args.details:
            for q, r, res in zip(questions, row["ranks"], row["results"]):
                print(f"      {'miss' if r is None else f'#{r}':>5}  {q['question']}")
                if args.show_chunks:
                    show_chunks(res, q, args.min_coverage, args.show_chunks)

    print(f"\nCompare chunk sizes with hit@Nw, not recall@k, and always against rand@Nw.")
    if len(questions) < 30:
        print(f"Only {len(questions)} questions: one question moves a score by {100 / len(questions):.0f} points. "
              "Treat small differences as noise.")

    meta = [args.questions.name, short_hash(args.questions.read_text(encoding="utf-8")),
            short_hash(*video_ids), len(questions), len(segs), args.min_coverage]
    write_csv(rows, header, meta)


if __name__ == "__main__":
    main()
