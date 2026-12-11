import re
import sys
from youtube_transcript_api import YouTubeTranscriptApi

def video_id(url: str) -> str:
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([\w-]{11})", url)
    if not m:
        raise ValueError("Invalid link")
    return m.group(1)

def segments(url: str, languages=("pt", "en")) -> list[tuple[float, str]]:
    """Return the captions as [(start_seconds, text), ...], keeping the timestamps."""
    t = YouTubeTranscriptApi().fetch(video_id(url), languages=languages)
    return [(s.start, s.text) for s in t]

def transcription(url: str, languages=("pt", "en")) -> str:
    return " ".join(text for _, text in segments(url, languages))

if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else input("Video link: ")
    text = transcription(url)
    print(text)
    with open("transcription.txt", "w", encoding="utf-8") as f:
        f.write(text)
