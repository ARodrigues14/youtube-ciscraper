"""Print the chunks of a YouTube video so you can check the cuts by eye.

    py inspect_chunks.py <url>
    py inspect_chunks.py <url> --max-words 150 --overlap 0.1
    py inspect_chunks.py <url> --chapters "0:00=Intro,2:30=Part 1,10:00=Outro"
    py inspect_chunks.py <url> --full          # print each chunk's whole text
"""
from __future__ import annotations

import argparse
import sys

from rag import chunk

TOKENS_PER_WORD = 1.45   # rough figure for Portuguese; the real count depends on the tokenizer
E5_MAX_TOKENS = 512      # multilingual-e5-small truncates anything longer, silently


def parse_time(text: str) -> float:
    """'1:05' -> 65.0, '1:02:03' -> 3723.0, '90' -> 90.0"""
    seconds = 0.0
    for part in text.strip().split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def parse_chapters(text: str) -> list[tuple[float, str]]:
    """'0:00=Intro,2:30=Part 1' -> [(0.0, 'Intro'), (150.0, 'Part 1')]"""
    chapters = []
    for item in text.split(","):
        time, _, title = item.partition("=")
        chapters.append((parse_time(time), title.strip() or "Untitled"))
    return chapters


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def shared_prefix_words(previous: str, current: str) -> int:
    """How many words at the start of `current` also end `previous` (the overlap)."""
    prev, cur = previous.split(), current.split()
    for n in range(min(len(prev), len(cur)), 0, -1):
        if prev[-n:] == cur[:n]:
            return n
    return 0


def show(chunks: list[dict], video: str | None, full: bool) -> None:
    for i, c in enumerate(chunks):
        words = len(c["text"].split())
        tokens = int(words * TOKENS_PER_WORD)
        title = f"  [{c['title']}]" if c["title"] else ""
        print(f"\n#{i}  {clock(c['start'])}  {words} words (~{tokens} tokens){title}")
        if video:
            print(f"    https://youtu.be/{video}?t={int(c['start'])}")
        if tokens > E5_MAX_TOKENS:
            print(f"    !! over {E5_MAX_TOKENS} tokens: the embedding model would ignore the end of this chunk")
        if i and (n := shared_prefix_words(chunks[i - 1]["text"], c["text"])):
            print(f"    overlap with previous: {n} words")
        if full:
            print("    " + c["text"])
        else:
            print(f"    start: {c['text'][:90]}...")
            print(f"    end:   ...{c['text'][-90:]}")

    sizes = [len(c["text"].split()) for c in chunks]
    print(f"\n{len(chunks)} chunks, words min/avg/max = {min(sizes)}/{sum(sizes) // len(sizes)}/{max(sizes)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("--max-words", type=int, default=200)
    parser.add_argument("--overlap", type=float, default=0.05, help="overlap ratio, e.g. 0.05 = 5%%")
    parser.add_argument("--chapters", help='"0:00=Intro,2:30=Part 1" (omit to use word mode)')
    parser.add_argument("--full", action="store_true", help="print the whole text of each chunk")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles often default to cp1252
    from transcription import segments, video_id  # imported here so --help works without the API installed

    segs = segments(args.url)
    print(f"{len(segs)} caption segments, {sum(len(t.split()) for _, t in segs):,} words")
    chapters = parse_chapters(args.chapters) if args.chapters else None
    chunks = chunk(segs, chapters=chapters, max_words=args.max_words, overlap_ratio=args.overlap)
    if not chunks:
        sys.exit("No chunks produced.")
    show(chunks, video_id(args.url), args.full)


if __name__ == "__main__":
    main()
