r"""Evaluate the final RAG (talon_rag.py): the real index, every video, the Docker models.

    .venv\Scripts\python.exe evaluate_talon.py                      # retrieval scores for talon_questions.json
    .venv\Scripts\python.exe evaluate_talon.py --details            # also show what came back for each miss
    .venv\Scripts\python.exe evaluate_talon.py --generate --model ai/gemma3   # also print the model's answers
    .venv\Scripts\python.exe evaluate_talon.py --chunks 400 600 800 --overlaps 0.1 0.2 0.3   # compare settings

Same questions format and same metrics as _rag_learning/evaluate.py, but the search runs against the
whole index (every video in talon_videos.txt), so the right chunk has to beat chunks from ~30 other
videos, as it does for a real user. Each run adds a line to talon_eval_results.csv, so you can compare
settings (CHUNK_CHARS, OVERLAP_CHARS, EMBED_MODEL in talon_rag.py) over time.

--chunks builds a temporary index in memory for every chunk size x overlap combination, from the
cached captions (no YouTube downloads), scores each one, and prints a ranked table. The saved index
in .rag_talon/ is not touched.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "_rag_learning"))  # reuse the metrics you wrote and tested there

from langchain_core.vectorstores import InMemoryVectorStore  # noqa: E402

import talon_rag as t  # noqa: E402
from evaluate import first_hit_rank, hit_within_budget, load_questions, mrr, recall_at_k  # noqa: E402
from transcription import video_id  # noqa: E402

QUESTIONS_FILE = ROOT / "talon_questions.json"
RESULTS_CSV = ROOT / "talon_eval_results.csv"
K_MAX = 10
KS = (1, 3, 5)
BUDGETS = (300, 1000)
MIN_COVERAGE = 0.5


def retrieve(store, question: str, k: int = K_MAX) -> list[dict]:
    """Search the index; return results in the shape the metrics expect."""
    return [{"video_id": d.metadata["video_id"], "title": d.metadata["title"], "start": d.metadata["start"],
             "end": d.metadata["end"], "text": d.page_content, "score": score}
            for d, score in store.similarity_search_with_score(question, k=k)]


def build_store(chunk_chars: int, overlap_chars: int) -> InMemoryVectorStore:
    """A throwaway index with these chunk settings, built from the cached captions only."""
    store = InMemoryVectorStore(t.make_embeddings())
    for url in t.read_video_list():
        vid = video_id(url)
        if not (t.SEGMENTS_DIR / f"{vid}.json").exists():
            continue  # never downloaded (or had no captions): skip rather than hit YouTube
        docs = t.load_video(url, chunk_chars, overlap_chars)
        store.add_documents(docs, ids=[f"{vid}-{n}" for n in range(len(docs))])
    return store


def score(store: InMemoryVectorStore, answerable: list[dict], chunk_chars: int, overlap_chars: int,
          details: bool, verbose: bool = True) -> dict:
    """Run every answerable question against the store; print per-question marks; return the CSV row."""
    indexed = t.indexed_videos(store)
    missing = sorted({q["video_id"] for q in answerable} - indexed)
    if missing:
        sys.exit(f"These question videos are not indexed: {missing}. Add them to talon_videos.txt and run talon_rag.py.")

    ranks, budget_hits = [], {b: [] for b in BUDGETS}
    for q in answerable:
        results = retrieve(store, q["question"])
        rank = first_hit_rank(results, q["video_id"], q["spans"], MIN_COVERAGE)
        ranks.append(rank)
        for b in BUDGETS:
            budget_hits[b].append(hit_within_budget(results, q["video_id"], q["spans"], MIN_COVERAGE, b))
        if not verbose:
            continue
        top = results[0]
        wrong_video = "" if top["video_id"] == q["video_id"] else f"  (top hit from: {top['title'][:30]})"
        mark = f"rank {rank}" if rank else "MISS  "
        print(f"  {'✓' if rank and rank <= 5 else '✗'} {mark:7} {q['question'][:60]}{wrong_video}")
        if details and (rank is None or rank > 5):
            for n, r in enumerate(results[:5], 1):
                print(f"        [{n}] {r['score']:.3f} {r['title'][:28]:28} {t.clock(r['start']):>6}-{t.clock(int(r['end'])):<6} "
                      f"{r['text'][:70]}...")

    row = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "embed_model": t.EMBED_MODEL,
           "chunk_chars": chunk_chars, "overlap_chars": overlap_chars,
           "n_videos": len(indexed), "n_chunks": len(store.store), "n_questions": len(answerable)}
    row.update({f"recall@{k}": round(recall_at_k(ranks, k), 3) for k in KS})
    row["mrr"] = round(mrr(ranks), 3)
    row.update({f"hit@{b}w": round(sum(h) / len(h), 3) for b, h in budget_hits.items()})
    return row


def save_row(row: dict) -> None:
    new_file = not RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def metrics(row: dict) -> str:
    return "  ".join(f"{k}={v}" for k, v in row.items() if k.startswith(("recall", "mrr", "hit")))


def sweep(answerable: list[dict], chunk_sizes: list[int], overlaps: list[float], details: bool) -> None:
    combos = [(c, int(o * c)) for c in chunk_sizes for o in overlaps]
    print(f"Comparing {len(combos)} settings on {len(answerable)} questions "
          f"(temporary indexes; .rag_talon/ is not changed)\n")
    rows = []
    for n, (c, o) in enumerate(combos, 1):
        started = time.monotonic()
        print(f"[{n}/{len(combos)}] {c} chars / {o} overlap: embedding...", end="", flush=True)
        store = build_store(c, o)
        row = score(store, answerable, c, o, details, verbose=details)
        save_row(row)
        rows.append(row)
        print(f" {len(store.store)} chunks, {time.monotonic() - started:.0f}s  |  {metrics(row)}")

    # hit@Nw compares fairly across chunk sizes (same amount of text read); recall@k favours big chunks.
    rows.sort(key=lambda r: (r["hit@1000w"], r["hit@300w"], r["mrr"]), reverse=True)
    print(f"\n{'chunk':>6} {'overlap':>7} {'chunks':>6} {'hit@300w':>8} {'hit@1000w':>9} {'mrr':>6} {'R@1':>5} {'R@5':>5}")
    for r in rows:
        print(f"{r['chunk_chars']:>6} {r['overlap_chars']:>7} {r['n_chunks']:>6} {r['hit@300w']:>8} "
              f"{r['hit@1000w']:>9} {r['mrr']:>6} {r['recall@1']:>5} {r['recall@5']:>5}")
    best = rows[0]
    print(f"\nBest: CHUNK_CHARS = {best['chunk_chars']}, overlap {best['overlap_chars']} "
          f"({best['overlap_chars'] / best['chunk_chars']:.0%}). All rows saved to {RESULTS_CSV.name}.")
    print("To use it: set those in talon_rag.py, then run talon_rag.py --reindex.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("questions", nargs="?", type=Path, default=QUESTIONS_FILE)
    parser.add_argument("--details", action="store_true", help="show the top results for every miss")
    parser.add_argument("--generate", action="store_true", help="also ask the chat model each question")
    parser.add_argument("--model", default=t.DEFAULT_MODEL, help="chat model for --generate")
    parser.add_argument("--k", type=int, default=5, help="chunks given to the model with --generate")
    parser.add_argument("--chunks", type=int, nargs="+", metavar="CHARS",
                        help="compare these chunk sizes (temporary indexes, saved index untouched)")
    parser.add_argument("--overlaps", type=float, nargs="+", metavar="FRACTION",
                        help="overlap fractions to try with --chunks (default: the one in talon_rag.py)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    answerable, unanswerable = load_questions(args.questions)

    if args.chunks or args.overlaps:
        if args.generate:
            sys.exit("--generate can't be combined with --chunks/--overlaps (it would ask every question per setting).")
        t.check_models(t.EMBED_MODEL)
        sweep(answerable, args.chunks or [t.CHUNK_CHARS], args.overlaps or [t.OVERLAP_CHARS / t.CHUNK_CHARS],
              args.details)
        return

    t.check_models(t.EMBED_MODEL, *([args.model] if args.generate else []))
    store = t.open_store(t.make_embeddings())
    if not store.store:
        sys.exit("The index is empty. Run talon_rag.py first.")
    if any("end" not in row["metadata"] for row in store.store.values()):
        sys.exit("The index is from an older version (chunks have no end time).\n"
                 "Rebuild it once: .venv\\Scripts\\python.exe talon_rag.py --reindex")
    # The index must have been built with the settings now in talon_rag.py, or the CSV row would lie.
    built_with = {(row["metadata"].get("chunk_chars"), row["metadata"].get("overlap_chars")) for row in store.store.values()}
    if built_with != {(t.CHUNK_CHARS, t.OVERLAP_CHARS)}:
        found = ", ".join(f"{c} chars / {o} overlap" if c else "unknown (older index)" for c, o in built_with)
        sys.exit(f"The index was built with: {found}\n"
                 f"talon_rag.py now says: {t.CHUNK_CHARS} chars / {t.OVERLAP_CHARS} overlap\n"
                 "Rebuild it first: .venv\\Scripts\\python.exe talon_rag.py --reindex  (or compare with --chunks)")

    print(f"Index: {len(t.indexed_videos(store))} videos, {len(store.store)} chunks  |  embeddings: {t.EMBED_MODEL}  "
          f"|  chunks: {t.CHUNK_CHARS} chars, {t.OVERLAP_CHARS} overlap")
    print(f"Questions: {len(answerable)} answerable, {len(unanswerable)} unanswerable\n")
    row = score(store, answerable, t.CHUNK_CHARS, t.OVERLAP_CHARS, args.details)
    print("\n" + metrics(row))
    save_row(row)
    print(f"Saved to {RESULTS_CSV.name}")

    if args.generate:
        # Generation can't be scored automatically here: read each answer and check it against the
        # timestamp. Unanswerable questions should get a plain "the excerpts don't say".
        chain = t.build_chain(store, args.k, t.make_llm(args.model))
        for q in answerable + unanswerable:
            kind = "UNANSWERABLE, should refuse" if q in unanswerable else \
                f"answer at {', '.join(t.clock(int(a)) for a, _ in q['spans'])}"
            print(f"\n{'=' * 70}\nQ: {q['question']}   ({kind})\n")
            print(chain.invoke(q["question"])["answer"].strip())


if __name__ == "__main__":
    main()
