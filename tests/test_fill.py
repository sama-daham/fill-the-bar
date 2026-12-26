"""Checks on the fill tool's input handling. Run: .venv/bin/python tests/test_fill.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from dataset import ARTISTS
from fill import find_artists, parse_line


def fails(function, text):
    try:
        function(text)
    except ValueError:
        return True
    return False


def test_parse_line():
    assert parse_line("I left my ___ inside the car") == ("I left my", "", "inside the car")
    assert parse_line("I left my <blank>") == ("I left my", "", "")
    assert parse_line("_ in the car") == ("", "", "in the car")
    assert parse_line("I left my ____, yeah") == ("I left my", ",", "yeah")
    assert parse_line("I’m ___ 'til (late)") == ("I'm", "", "'til (late)")
    assert all(fails(parse_line, t) for t in ("no blank", "two ___ in ___", "___", ""))


def test_find_artists():
    assert find_artists("") == find_artists("ALL") == ARTISTS
    assert find_artists("weeknd") == find_artists("The Weeknd") == ["The Weeknd"]
    assert find_artists("kend") == ["Kendrick Lamar"] and find_artists("21") == ["21 Savage"]
    assert find_artists("1") == [ARTISTS[0]] and find_artists("travis") == ["Travis Scott"]
    assert all(fails(find_artists, t) for t in ("d", "99", "adele"))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
