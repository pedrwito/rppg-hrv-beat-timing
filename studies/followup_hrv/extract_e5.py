"""E5 extraction: fine face-coordinate tile grids for the published region-selection / weighting methods.

One decoding pass per video (OpenCV; saved MediaPipe landmarks from rppg.ubfc.landmarks, held when detection fails,
as in rppg.masks.extract_traces). Masks are rppg.masks.landmark_regions (standard section 2).
Grids are in face coordinates (u: image left -1 .. right +1, v: forehead -1 .. chin +1, from the landmark bounding box),
so a tile follows the face; every tile is intersected with face skin.
  g16   16 x 16 grid (~1/16 of the face per tile: the granularity of DistancePPG's and Kiddle's 20x20 px blocks at their
        camera distances)
  g9    9 x 9 grid (Face2PPG's normalised-face grid)
Per frame and tile: mean R, G, B and pixel count. Per tile (whole video): the share of its pixels inside the forehead,
cheek_left, cheek_right, chin and nose landmark regions (for anatomical labels and region shares of the weights; also
used by e5_stress.py to render one shared noise realisation).
Zone landmarks: per frame, the face-coordinate v of landmark 9 (between the brows), 1 (nose tip), 0 (upper lip) and 152
(chin), stored as their medians, so every tile can be put in a zone: upper (above the brows: forehead), middle (brows to
upper lip: cheeks, nose), lower (below the upper lip: mouth sides, chin).
Also per frame: the nose region (inside face skin) RGB and count, for Kossack 2021's five-ROI selection.
Frames are indexed by sample; their times come from the camera clock (C.times) downstream, never from k / fps.
Output: results/tiles_e5/<subject>.npz. The current files are copies of the pre-port extraction
(output/followup/v2/extract_e5.py), whose masks are identical to rppg.masks.landmark_regions; existing files are kept
unless --force.
Run from studies/followup_hrv:  python extract_e5.py [subjects...] [--force]
"""
from __future__ import annotations
import sys
from multiprocessing import Pool
import numpy as np
import cv2

import common as C
from rppg import ubfc
from rppg.masks import landmark_regions, hull

OUT = C.RES / "tiles_e5"
NOSE = [168, 6, 197, 195, 5, 4, 45, 275, 48, 278, 115, 344, 220, 440, 98, 327]      # nose bridge to alae (MediaPipe)
AREAS = ["forehead", "cheek_left", "cheek_right", "chin", "nose"]
GRIDS = {"g16": 16, "g9": 9}


def extract(subject, max_frames=None):
    """Tile traces of one recording as a dict ready for np.savez (max_frames: for tests only)."""
    lms, valid = ubfc.landmarks(subject)
    if max_frames is not None:
        valid = valid[:max_frames]
    cap = cv2.VideoCapture(str(ubfc.video_path(subject)))
    rgb = {g: [] for g in GRIDS}; cnt = {g: [] for g in GRIDS}
    area_hits = {g: np.zeros((len(AREAS), G * G)) for g, G in GRIDS.items()}; tot = {g: np.zeros(G * G) for g, G in GRIDS.items()}
    nose_rgb, nose_n = [], []; zv = []
    last = None; i = 0
    while i < len(valid):
        ok, f = cap.read()
        if not ok:
            break
        if valid[i] or last is None:
            last = lms[i].astype(np.float32)
        h, w = f.shape[:2]
        rm = landmark_regions(last, (h, w)); face = rm["face_skin"] > 0
        nm = np.zeros((h, w), np.uint8); hull(nm, last[NOSE]); nose = face & (nm > 0)
        lo, hi = last.min(0), last.max(0); c, half = (lo + hi) / 2, (hi - lo) / 2
        zv.append([(last[k, 1] - c[1]) / half[1] for k in (9, 1, 0, 152)])
        ys, xs = np.nonzero(face)
        u = (xs - c[0]) / half[0]; v = (ys - c[1]) / half[1]
        px = f[ys, xs, ::-1].astype(np.float64)                                   # BGR -> RGB
        amask = [rm["forehead"][ys, xs] > 0, rm["cheek_left"][ys, xs] > 0, rm["cheek_right"][ys, xs] > 0,
                 rm["chin"][ys, xs] > 0, nose[ys, xs]]
        for g, G in GRIDS.items():
            e = np.linspace(-1, 1, G + 1)
            tid = np.clip(np.digitize(v, e) - 1, 0, G - 1) * G + np.clip(np.digitize(u, e) - 1, 0, G - 1)
            n = np.bincount(tid, minlength=G * G).astype(float)
            sums = np.stack([np.bincount(tid, weights=px[:, k], minlength=G * G) for k in range(3)], 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                rgb[g].append((sums / n[:, None]).astype(np.float32))
            cnt[g].append(n.astype(np.int32))
            if i % 10 == 0:                                                    # anatomical labels: sampled frames
                for a, m in enumerate(amask):
                    area_hits[g][a] += np.bincount(tid[m], minlength=G * G)
                tot[g] += n
        c_ = int(nose.sum())
        nose_rgb.append(cv2.mean(f, mask=nose.astype(np.uint8))[:3][::-1] if c_ else [np.nan] * 3); nose_n.append(c_)
        i += 1
    cap.release()
    save = dict(nose=np.asarray(nose_rgb, float), n_nose=np.asarray(nose_n), areas=np.array(AREAS),
                zone_v=np.median(np.asarray(zv), 0))                                # v of brows, nose tip, upper lip, chin
    for g, G in GRIDS.items():
        cu = (np.linspace(-1, 1, G + 1)[:-1] + np.linspace(-1, 1, G + 1)[1:]) / 2
        uu, vv = np.meshgrid(cu, cu)
        save[f"{g}_rgb"] = np.asarray(rgb[g]); save[f"{g}_n"] = np.asarray(cnt[g])
        save[f"{g}_u"] = uu.ravel(); save[f"{g}_v"] = vv.ravel()
        save[f"{g}_area_share"] = (area_hits[g] / np.maximum(tot[g], 1)[None, :]).astype(np.float32)   # (areas, tiles)
    return save


def work(subject, force=False):
    out = OUT / f"{subject}.npz"
    if out.exists() and not force:
        return f"{subject} exists"
    save = extract(subject)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **save)
    return f"{subject} done ({len(save['n_nose'])} frames)"


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    subs = args or C.subjects()
    with Pool(C.WORKERS) as pool:
        for m in pool.starmap(work, [(s, "--force" in sys.argv) for s in subs], chunksize=1):
            print(m, flush=True)
