r"""Index YouTube videos and search them, to see what retrieval returns before any LLM is involved.

    .venv\Scripts\python.exe _rag_learning\search_videos.py <url> [<url> ...]      # index (or reuse) and ask
    .venv\Scripts\python.exe _rag_learning\search_videos.py                         # ask over what is already indexed
    .venv\Scripts\python.exe _rag_learning\search_videos.py <url> --k 3 --max-words 150 --reindex
    .venv\Scripts\python.exe _rag_learning\search_videos.py --answer --show-prompt   # full RAG: retrieve + Claude

The index is saved in .rag/ so a video is only downloaded and embedded once.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from inspect_chunks import clock
from rag import Index, build_prompt, chunk, generate, search

INDEX_DIR = Path(__file__).parent / ".rag"


def video_title(url: str) -> str | None:
    query = urllib.parse.urlencode({"url": url, "format": "json"})
    try:
        with urllib.request.urlopen(f"https://www.youtube.com/oembed?{query}", timeout=10) as r:
            return json.load(r).get("title")
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("urls", nargs="*")
    parser.add_argument("--k", type=int, default=5, help="how many chunks to return")
    parser.add_argument("--max-words", type=int, default=200)
    parser.add_argument("--overlap", type=float, default=0.05)
    parser.add_argument("--reindex", action="store_true", help="re-download and re-embed the given videos")
    parser.add_argument("--answer", action="store_true", help="also send the chunks to Claude for an answer")
    parser.add_argument("--show-prompt", action="store_true", help="print the exact prompt sent to Claude")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    index = Index.load(INDEX_DIR) if (INDEX_DIR / "chunks.json").exists() else Index()
    if args.urls:
        from transcription import segments, video_id

        for url in args.urls:
            vid = video_id(url)
            if vid in index.videos() and not args.reindex:
                print(f"{vid}: already indexed")
                continue
            title = video_title(url) or vid
            print(f"{vid}: downloading and embedding '{title}'...")
            index.add(vid, chunk(segments(url), max_words=args.max_words, overlap_ratio=args.overlap), title)
        index.save(INDEX_DIR)
    if not len(index):
        sys.exit("The index is empty. Pass at least one YouTube link.")
    print(f"\nIndex: {len(index.videos())} videos, {len(index)} chunks.")

    while True:
        query = input("\nQuestion (Enter to quit): ").strip()
        if not query:
            break
        results = search(index, query, k=args.k)
        print("\n-- Retrieved --")
        for rank, r in enumerate(results, 1):
            chapter = f" [{r['chapter']}]" if r["chapter"] else ""
            print(f"\n[{rank}] score {r['score']:.3f}  {r['title']}{chapter}  {clock(r['start'])}")
            print(f"    https://youtu.be/{r['video_id']}?t={int(r['start'])}")
            print(f"    {r['text'][:160]}...")
        if args.answer and results:
            prompt = build_prompt(query, results)
            if args.show_prompt:
                print(f"\n-- Prompt ({len(prompt.split())} words) --\n{prompt}")
            print("\n-- Answer (Claude is thinking...) --\n")
            print(generate(prompt))


if __name__ == "__main__":
    main()
