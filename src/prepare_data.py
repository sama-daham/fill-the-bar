"""Turn data/lyrics.jsonl into clean train/val/test lines.

Whole songs go to one split, and different versions of a song stay together.
"""
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

DATA = Path("data")
MIN_WORDS, MAX_WORDS = 4, 20
CONTEXT_LINES = 2  # how many earlier lines to keep with each line
VAL_FRACTION = TEST_FRACTION = 0.1
SEED = 0

ALIASES = {
    "Kendrick Lamar": {"kendrick", "k.dot", "k-dot", "k dot"},
    "Travis Scott": {"travi$ scott", "travis"},
    "The Weeknd": {"weeknd", "abel"},
    "Don Toliver": {"don"},
    "21 Savage": {"21", "savage"},
}
NOT_A_SONG = re.compile(
    r"\b(interview|voice ?mail|speech|track ?list|album art|liner notes|credits)\b", re.I
)
SNIPPET_NOTE = re.compile(
    r"^\W*(lyrics (from|will be)\b.*|(from )?snippets?)\W*$", re.I
)
# Labels that describe the audio and don't say who is performing.
STAGE_NOTE = re.compile(r"produced by|instrumental|beat (switch|break)|^\W*$|^\W*\d*x\d*\W*$", re.I)
SECTION_WORDS = re.compile(
    r"\b(pre|post|verse|chorus|chrous|hook|intro|outro|bridge|refrain|interlude|break|"
    r"breakdown|part|open|spoken|word|skit|segue|sample|chant|harmonizing|drop|poem|"
    r"snippet|end|[ivx]+|\d+(?!\s*savage))\b",
    re.I,
)


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)  # odd spaces and fancy letters
    text = re.sub("[\u200b\u200c\u200d\ufeff\ufffd]", "", text)
    text = text.translate(str.maketrans("’‘´“”‚е", "'''\"\",e"))  # last one is Cyrillic
    return re.sub(r"\s+", " ", text).strip()


def normalize(line):
    """A loose form of a line, for spotting repeats."""
    return re.sub(r"[^a-z0-9 ]", "", line.lower()).strip()


def label_is_ours(label, artist):
    """Is this section performed by the artist alone? None means the label doesn't say."""
    if STAGE_NOTE.search(label):
        return None
    who = label.split(":", 1)[1] if ":" in label else SECTION_WORDS.sub(" ", label)
    who = re.sub(r"^[\s\-–—&,.?()]+|[\s\-–—&,.?()]+$", "", who).lower()
    if not who:
        return "?" not in label
    return who == artist.lower() or who in ALIASES.get(artist, set())


def song_lines(song, dropped):
    """Unique, usable lines by the song's own artist, as {line: lines just before it}."""
    lines, seen, ours, recent = {}, set(), True, []
    for raw in song["lyrics"].splitlines():
        line = clean_text(raw)
        if not line or SNIPPET_NOTE.match(line):
            continue
        label = re.fullmatch(r"\[([^\]]*)\](\W*x?\d*\W*)", line)
        if label:
            verdict = label_is_ours(label.group(1), song["artist"])
            ours = ours if verdict is None else verdict
            continue
        if not ours:
            dropped["guest or shared"] += 1
            recent = []  # never use someone else's words as context
            continue
        if "[" in line or "]" in line:
            dropped["unclear transcription"] += 1
            recent = []
            continue
        if not MIN_WORDS <= len(line.split()) <= MAX_WORDS:
            dropped["too short or long"] += 1
        elif normalize(line) in seen or not normalize(line):
            dropped["repeat within song"] += 1
        else:
            seen.add(normalize(line))
            lines[line] = list(recent)
        # Short and repeated lines aren't practice examples, but they are still context.
        recent = (recent + [line])[-CONTEXT_LINES:] if len(line.split()) <= MAX_WORDS else []
    return lines


def group_versions(songs):
    """Group songs that share enough lines to be versions of each other."""
    parent = list(range(len(songs)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    songs_with = defaultdict(list)
    for i, song in enumerate(songs):
        for line in {normalize(l) for l in song["lines"]}:
            songs_with[line].append(i)

    shared = Counter()
    for ids in songs_with.values():
        if len(ids) <= 10:  # a line in many songs is a stock phrase, not a version
            shared.update(combinations(ids, 2))
    for (i, j), n in shared.items():
        smaller = min(len(songs[i]["lines"]), len(songs[j]["lines"]))
        if n >= 2 and n / smaller >= 0.2:
            parent[find(i)] = find(j)

    groups = defaultdict(list)
    for i, song in enumerate(songs):
        groups[find(i)].append(song)
    return list(groups.values())


def split_groups(groups):
    """Give each artist about 80/10/10 of their lines, moving whole groups."""
    by_artist = defaultdict(list)
    for group in groups:
        by_artist[group[0]["artist"]].append(group)

    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(SEED)
    for artist in sorted(by_artist):
        artist_groups = by_artist[artist]
        rng.shuffle(artist_groups)
        total = sum(len(s["lines"]) for g in artist_groups for s in g)
        filled = Counter()
        for group in artist_groups:
            size = sum(len(s["lines"]) for s in group)
            name = "train"
            for held_out, fraction in (("test", TEST_FRACTION), ("val", VAL_FRACTION)):
                if filled[held_out] + size <= fraction * total * 1.05:
                    name = held_out
                    break
            filled[name] += size
            splits[name].extend(group)
    return splits


def main():
    dropped, songs = Counter(), []
    with (DATA / "lyrics.jsonl").open() as f:
        for row in map(json.loads, f):
            if NOT_A_SONG.search(row["title"]):
                dropped["songs that aren't songs"] += 1
                continue
            lines = song_lines(row, dropped)
            if lines:
                songs.append({"artist": row["artist"], "title": row["title"], "lines": list(lines), "context": lines})

    groups = group_versions(songs)
    for group in groups:  # keep one copy of a line, however many versions it is in
        seen = set()
        for song in group:
            unique = [l for l in song["lines"] if normalize(l) not in seen]
            dropped["repeat in another version"] += len(song["lines"]) - len(unique)
            seen |= {normalize(l) for l in unique}
            song["lines"] = unique
    splits = split_groups(groups)
    print(f"{len(songs)} songs in {len(groups)} groups, largest {max(map(len, groups))}")

    # Stock lines still turn up in unrelated songs, so remove any overlap that is left.
    seen = set()
    for name in ("train", "val", "test"):
        counts = Counter()
        with (DATA / f"{name}.jsonl").open("w") as f:
            for song in splits[name]:
                for line in song["lines"]:
                    if name != "train" and normalize(line) in seen:
                        dropped["held-out line seen elsewhere"] += 1
                        continue
                    counts[song["artist"]] += 1
                    row = {"artist": song["artist"], "title": song["title"], "line": line,
                           "context": song["context"][line]}
                    f.write(json.dumps(row) + "\n")
        seen |= {normalize(l) for s in splits[name] for l in s["lines"]}
        print(f"{name}: {sum(counts.values())} lines {dict(counts.most_common())}")
    print("dropped:", dict(dropped))


if __name__ == "__main__":
    main()
