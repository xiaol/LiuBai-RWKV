"""Where the studio sits in the checkout.

The studio lives at <root>/src/studio in the LiuBai-RWKV repo; it also runs
from <root>/studio when checked out beside the source tree. SRC is the
directory holding tools/gen_song.py (the model code), ROOT its parent (the
directory holding ckpt/, msvae/ and venv/).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_src(start=HERE):
    for p in (start, *start.parents):
        for cand in (p, p / "src"):
            if (cand / "tools" / "gen_song.py").is_file():
                return cand
    return start.parent


SRC = find_src()
ROOT = SRC.parent
