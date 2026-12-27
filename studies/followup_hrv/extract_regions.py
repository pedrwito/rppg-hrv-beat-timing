"""Region traces for every UBFC recording (rppg.masks.extract_traces): one OpenCV decoding pass per video with the saved
MediaPipe landmarks; masks face, forehead, cheek_left, cheek_right, chin, top, bottom, no_lower, no_forehead, all inside
face skin. These are the shared standard traces (rppg.paths.FACE_TRACES) that every study reads.

  python extract_regions.py [subjects...] [--force]     -> results/regions/<subject>.npz (existing files are skipped)
"""
from __future__ import annotations
import sys
from multiprocessing import Pool
import numpy as np
import common as C
from rppg import masks, ubfc


def work(args):
    subject, force = args
    out = C.REGIONS / f"{subject}.npz"
    if out.exists() and not force:
        return f"{subject} exists"
    lms, valid = ubfc.landmarks(subject)
    np.savez_compressed(out, **masks.extract_traces(ubfc.video_path(subject), lms, valid))
    return f"{subject} done"


if __name__ == "__main__":
    subs = [a for a in sys.argv[1:] if not a.startswith("--")] or C.subjects()
    force = "--force" in sys.argv
    C.REGIONS.mkdir(parents=True, exist_ok=True)
    with Pool(C.WORKERS) as pool:
        for msg in pool.imap_unordered(work, [(s, force) for s in subs]):
            print(msg, flush=True)
