r"""Evaluate the final RAG (talon_rag.py): the real index, every video, the Docker models.

    .venv\Scripts\python.exe evaluate_talon.py                      # retrieval scores for talon_questions.json
    .venv\Scripts\python.exe evaluate_talon.py --details            # also show what came back for each miss
    .venv\Scripts\python.exe evaluate_talon.py --generate --model ai/gemma3   # also print the model's answers

Same questions format and same metrics as _rag_learning/evaluate.py, but the search runs against the
whole index (every video in talon_videos.txt), so the right chunk has to beat chunks from ~30 other
videos, as it does for a real user. Each run adds a line to talon_eval_results.csv, so you can compare
settings (CHUNK_CHARS, OVERLAP_CHARS, EMBED_MODEL in talon_rag.py) over time.
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "_rag_learning"))  # reuse the metrics you wrote and tested there

import talon_rag as t  # noqa: E402
from evaluate import first_hit_rank, hit_within_budget, load_questions, mrr, recall_at_k  # noqa: E402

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("questions", nargs="?", type=Path, default=QUESTIONS_FILE)
    parser.add_argument("--details", action="store_true", help="show the top results for every miss")
    parser.add_argument("--generate", action="store_true", help="also ask the chat model each question")
    parser.add_argument("--model", default=t.DEFAULT_MODEL, help="chat model for --generate")
    parser.add_argument("--k", type=int, default=5, help="chunks given to the model with --generate")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    answerable, unanswerable = load_questions(args.questions)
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
                 "Rebuild it first: .venv\\Scripts\\python.exe talon_rag.py --reindex")
    indexed = t.indexed_videos(store)
    missing = sorted({q["video_id"] for q in answerable} - indexed)
    if missing:
        sys.exit(f"These question videos are not indexed: {missing}. Add them to talon_videos.txt and run talon_rag.py.")

    print(f"Index: {len(indexed)} videos, {len(store.store)} chunks  |  embeddings: {t.EMBED_MODEL}  "
          f"|  chunks: {t.CHUNK_CHARS} chars, {t.OVERLAP_CHARS} overlap")
    print(f"Questions: {len(answerable)} answerable, {len(unanswerable)} unanswerable\n")

    ranks, budget_hits = [], {b: [] for b in BUDGETS}
    for q in answerable:
        results = retrieve(store, q["question"])
        rank = first_hit_rank(results, q["video_id"], q["spans"], MIN_COVERAGE)
        ranks.append(rank)
        for b in BUDGETS:
            budget_hits[b].append(hit_within_budget(results, q["video_id"], q["spans"], MIN_COVERAGE, b))
        top = results[0]
        wrong_video = "" if top["video_id"] == q["video_id"] else f"  (top hit from: {top['title'][:30]})"
        mark = f"rank {rank}" if rank else "MISS  "
        print(f"  {'✓' if rank and rank <= 5 else '✗'} {mark:7} {q['question'][:60]}{wrong_video}")
        if args.details and (rank is None or rank > 5):
            for n, r in enumerate(results[:5], 1):
                print(f"        [{n}] {r['score']:.3f} {r['title'][:28]:28} {t.clock(r['start']):>6}-{t.clock(int(r['end'])):<6} "
                      f"{r['text'][:70]}...")

    row = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "embed_model": t.EMBED_MODEL,
           "chunk_chars": t.CHUNK_CHARS, "overlap_chars": t.OVERLAP_CHARS,
           "n_videos": len(indexed), "n_chunks": len(store.store), "n_questions": len(answerable)}
    row.update({f"recall@{k}": round(recall_at_k(ranks, k), 3) for k in KS})
    row["mrr"] = round(mrr(ranks), 3)
    row.update({f"hit@{b}w": round(sum(h) / len(h), 3) for b, h in budget_hits.items()})

    print("\n" + "  ".join(f"{k}={v}" for k, v in row.items() if k.startswith(("recall", "mrr", "hit"))))
    new_file = not RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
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
