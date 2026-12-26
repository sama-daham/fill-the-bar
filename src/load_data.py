import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset

ARTISTS = {
    "Don Toliver",
    "Drake",
    "21 Savage",
    "Kendrick Lamar",
    "SZA",
    "Travis Scott",
    "The Weeknd",
}
OUT_PATH = Path("data/lyrics.jsonl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only scan the first N rows")
    args = parser.parse_args()

    ds = load_dataset(
        "theelderemo/genius-lyrics-cleaned",
        split="train",
        streaming=True,
    )
    if args.limit is not None:
        ds = ds.take(args.limit)
    counts = Counter()

    OUT_PATH.parent.mkdir(exist_ok=True)
    with OUT_PATH.open("w") as f:
        for i, row in enumerate(ds, start=1):
            if i % 1000 == 0 and (args.limit or i % 50_000 == 0):
                print(f"{i} rows scanned, {sum(counts.values())} kept", flush=True)

            if row["artist"] not in ARTISTS:
                continue

            counts[row["artist"]] += 1

            song = {
                "artist": row["artist"],
                "title": row["title"],
                "year": row["year"],
                "lyrics": row["lyrics"],
            }
            f.write(json.dumps(song) + "\n")

    # sorted highest first
    for artist, n in counts.most_common():
        print(f"{artist}: {n}")
    print(f"Total songs: {sum(counts.values())}")


if __name__ == "__main__":
    main()
    # PyArrow's thread pool can hang during normal interpreter shutdown after a
    # stream is stopped early. The output file is already closed, so exit directly.
    sys.stdout.flush()
    os._exit(0)
