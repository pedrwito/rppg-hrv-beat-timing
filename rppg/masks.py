"""Face masks from MediaPipe FaceMesh landmarks (478 points incl. iris) and per-frame region traces (standard section 2).

face_skin  face oval minus eyes, brows and lips (each feature hull dilated by 4 % of the face height)
forehead   between the upper brow line and the top of the face oval, trimmed 20 % away from the hairline and 15 %
           above the brows
cheek_left / cheek_right   landmark hulls, named by IMAGE side (the 116-series points appear on the image left)
chin       between the lower lip and the jaw line, trimmed 20 % / 12 %
Every region trace is restricted to face_skin (the unrestricted forehead and chin spilled 8-35 % of their pixels onto
hair, background or neck). Extra masks: top / bottom of face skin split at the nose tip (landmark 1), no_lower (above
the upper lip, landmark 0), no_forehead (face skin minus forehead).
Frames where detection failed reuse the last valid landmarks.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import cv2

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
FOREHEAD_TOP = [54, 103, 67, 109, 10, 338, 297, 332, 284]
BROW_UPPER = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
LEFT_CHEEK = [116, 117, 118, 119, 100, 142, 203, 206, 207, 147, 123]
RIGHT_CHEEK = [345, 346, 347, 348, 329, 371, 423, 426, 427, 376, 352]
LIP_BOTTOM = [181, 84, 17, 314, 405]
CHIN_BOTTOM = [176, 148, 152, 377, 400]

REGIONS = ["face", "forehead", "cheek_left", "cheek_right", "chin"]
ALL_MASKS = REGIONS + ["top", "bottom", "no_lower", "no_forehead"]


def hull(mask, pts, value=255):
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pts).astype(np.int32)), value)


def landmark_regions(lm: np.ndarray, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Unrestricted uint8 masks: face_skin, forehead, cheek_left, cheek_right, chin."""
    h, w = shape
    lm = lm.astype(np.float32)
    face_h = np.linalg.norm(lm[10] - lm[152])
    face = np.zeros((h, w), np.uint8); hull(face, lm[FACE_OVAL])
    holes = np.zeros((h, w), np.uint8)
    for idx in (LEFT_EYE, RIGHT_EYE, LEFT_BROW, RIGHT_BROW, LIPS):
        hull(holes, lm[idx])
    k = max(3, int(round(face_h * 0.04)) | 1)
    holes = cv2.dilate(holes, np.ones((k, k), np.uint8))
    out = {"face_skin": cv2.bitwise_and(face, cv2.bitwise_not(holes))}
    brow, top = lm[BROW_UPPER], lm[FOREHEAD_TOP]
    brow_c = brow.mean(0)
    fh = np.zeros((h, w), np.uint8)
    hull(fh, np.vstack([top + 0.20 * (brow_c - top), brow + 0.15 * (top.mean(0) - brow_c)]))
    out["forehead"] = fh
    for name, idx in (("cheek_left", LEFT_CHEEK), ("cheek_right", RIGHT_CHEEK)):
        m = np.zeros((h, w), np.uint8); hull(m, lm[idx]); out[name] = m
    lip, jaw = lm[LIP_BOTTOM], lm[CHIN_BOTTOM]
    m = np.zeros((h, w), np.uint8); hull(m, np.vstack([lip + 0.20 * (jaw - lip), jaw + 0.12 * (lip - jaw)])); out["chin"] = m
    return out


def frame_masks(lm: np.ndarray, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Boolean masks of ALL_MASKS, every one restricted to face skin."""
    h, _ = shape
    rm = landmark_regions(lm, shape)
    face = rm["face_skin"] > 0
    fh = face & (rm["forehead"] > 0)
    yy = np.arange(h, dtype=np.float32)[:, None]
    return {"face": face, "forehead": fh, "cheek_left": face & (rm["cheek_left"] > 0),
            "cheek_right": face & (rm["cheek_right"] > 0), "chin": face & (rm["chin"] > 0),
            "top": face & (yy < lm[1, 1]), "bottom": face & (yy >= lm[1, 1]),
            "no_lower": face & (yy < lm[0, 1]), "no_forehead": face & ~fh}


def extract_traces(video: Path, lms: np.ndarray, valid: np.ndarray, masks=ALL_MASKS) -> dict:
    """One decoding pass (OpenCV). Per frame and mask: mean R, G, B (RGB order), pixel count and pixel-weighted mean
    row / column. Returns a dict ready for np.savez: <mask> (N,3), n_<mask>, row_<mask>, col_<mask>, valid, n_frames,
    height, width."""
    cap = cv2.VideoCapture(str(video))
    rec = {m: dict(rgb=[], n=[], row=[], col=[]) for m in masks}
    last = None; i = 0; h = w = 0
    while i < len(valid):
        ok, f = cap.read()
        if not ok:
            break
        if valid[i] or last is None:
            last = lms[i].astype(np.float32)
        h, w = f.shape[:2]
        mk = frame_masks(last, (h, w))
        for m in masks:
            m8 = mk[m].astype(np.uint8)
            mo = cv2.moments(m8, binaryImage=True); c = mo["m00"]; r = rec[m]
            if c > 0:
                r["rgb"].append(cv2.mean(f, mask=m8)[:3][::-1]); r["n"].append(int(c))
                r["row"].append(mo["m01"] / c); r["col"].append(mo["m10"] / c)
            else:
                r["rgb"].append([np.nan] * 3); r["n"].append(0); r["row"].append(np.nan); r["col"].append(np.nan)
        i += 1
    cap.release()
    out = dict(height=h, width=w, n_frames=i, valid=np.asarray(valid[:i]))
    for m, r in rec.items():
        out[m] = np.asarray(r["rgb"], float); out[f"n_{m}"] = np.asarray(r["n"])
        out[f"row_{m}"] = np.asarray(r["row"], float); out[f"col_{m}"] = np.asarray(r["col"], float)
    return out
