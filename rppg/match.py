"""Beat matching (standard section 6).

`match` is the scoring standard: maximum-cardinality monotone matching between reference and rPPG beats within a
tolerance, ties broken by the smallest total residual (dynamic programming). It replaces the greedy nearest-unused
matcher of the follow-up v2 code, which dropped a reference beat whenever its nearest rPPG beat was already taken
instead of trying the next one. `nearest_offsets` is a fast greedy variant used only inside delay searches, where
only the count of matches near a candidate delay matters."""
from __future__ import annotations
import numpy as np

try:
    from numba import njit
except ImportError:                                   # numba is optional; the pure-Python path is just slower
    def njit(*args, **kwargs):
        return lambda f: f

TOLERANCE_S = 0.15   # max |rPPG - (reference + delay)|: about 3 SD of rPPG timing jitter, and half the shortest
                     # plausible beat interval (0.3 s), so a match can never reach the neighbouring beat


@njit(cache=True)
def _ordered_pairs(c, v, tolerance):
    n, m = len(c), len(v)
    count = np.zeros((n + 1, m + 1), np.int32)
    cost = np.zeros((n + 1, m + 1))
    action = np.zeros((n + 1, m + 1), np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            k, e, a = count[i - 1, j], cost[i - 1, j], 1
            if count[i, j - 1] > k or (count[i, j - 1] == k and cost[i, j - 1] < e):
                k, e, a = count[i, j - 1], cost[i, j - 1], 2
            d = abs(c[i - 1] - v[j - 1])
            if d <= tolerance:
                kk, ee = count[i - 1, j - 1] + 1, cost[i - 1, j - 1] + d
                if kk > k or (kk == k and ee <= e):
                    k, e, a = kk, ee, 3
            count[i, j], cost[i, j], action[i, j] = k, e, a
    pairs = np.empty((count[n, m], 2), np.int64)
    i, j, p = n, m, len(pairs) - 1
    while i > 0 and j > 0:
        a = action[i, j]
        if a == 3:
            pairs[p, 0], pairs[p, 1] = i - 1, j - 1
            p -= 1; i -= 1; j -= 1
        elif a == 1:
            i -= 1
        else:
            j -= 1
    return pairs


def match(ref, rb, tolerance=TOLERANCE_S):
    """Optimal ordered matching. ref, rb: beat times on the same clock (delay already removed from rb).
    Returns (ref_sorted, rb_sorted, pairs) with pairs[:, 0] indexing ref and pairs[:, 1] indexing rb."""
    c = np.sort(np.asarray(ref, float)); v = np.sort(np.asarray(rb, float))
    if tolerance < 0 or not (np.all(np.isfinite(c)) and np.all(np.isfinite(v))):
        raise ValueError("beat times must be finite and the tolerance non-negative")
    if len(c) == 0 or len(v) == 0:
        return c, v, np.zeros((0, 2), np.int64)
    return c, v, _pairs_by_segment(c, v, float(tolerance))


def _pairs_by_segment(c, v, tolerance):
    """The same optimal matching, computed piecewise: wherever two consecutive beats of the merged lists are more than
    `tolerance` apart, no matched pair can straddle the gap, so the problem splits into independent pieces (count and
    total residual are sums over pieces). Same result as one dynamic programme over everything, but O(beats) instead
    of O(n * m), which matters when numba is unavailable (it does not support NumPy 2.4)."""
    s = np.sort(np.concatenate([c, v]))
    gaps = np.flatnonzero(np.diff(s) > tolerance)
    cuts = (s[gaps] + s[gaps + 1]) / 2
    ci = np.r_[0, np.searchsorted(c, cuts), len(c)]
    vi = np.r_[0, np.searchsorted(v, cuts), len(v)]
    out = []
    for k in range(len(ci) - 1):
        a0, a1, b0, b1 = ci[k], ci[k + 1], vi[k], vi[k + 1]
        if a1 > a0 and b1 > b0:
            pr = _ordered_pairs(c[a0:a1], v[b0:b1], tolerance)
            if len(pr):
                out.append(pr + np.array([a0, b0]))
    return np.concatenate(out).astype(np.int64) if out else np.zeros((0, 2), np.int64)


def offsets(matching):
    """Per reference beat, rPPG - reference (s) for matched beats, NaN for missed ones."""
    c, v, pairs = matching
    off = np.full(len(c), np.nan)
    off[pairs[:, 0]] = v[pairs[:, 1]] - c[pairs[:, 0]]
    return off


def interval_errors(matching, exclude=()):
    """rPPG interval minus reference interval (s) for consecutive matched pairs that are consecutive in BOTH lists
    (no interval may jump over a missed or an extra beat) and do not touch an excluded interval.
    Returns (errors, reference_interval_midpoints)."""
    c, v, pairs = matching
    if len(pairs) < 2:
        return np.zeros(0), np.zeros(0)
    left, right = pairs[:-1], pairs[1:]
    ok = np.all(right - left == 1, axis=1)
    a, b = c[left[:, 0]], c[right[:, 0]]
    for g0, g1 in exclude:
        ok &= ~((a <= g1) & (b >= g0))
    err = (v[right[ok, 1]] - v[left[ok, 1]]) - (b[ok] - a[ok])
    return err, (a[ok] + b[ok]) / 2


# ------------------------------------------------------------------ delay search helpers
def nearest_offsets(rb, ref, tol):
    """Greedy, fast: per reference beat the nearest rPPG beat within tol (one rPPG beat per reference beat)."""
    rb = np.asarray(rb, float); ref = np.asarray(ref, float)
    off = np.full(len(ref), np.nan)
    if len(rb) < 2:
        return off
    j = np.clip(np.searchsorted(rb, ref), 1, len(rb) - 1)
    near = np.where(np.abs(rb[j - 1] - ref) <= np.abs(rb[j] - ref), j - 1, j)
    d = rb[near] - ref
    first = np.ones(len(ref), bool); first[1:] = near[1:] != near[:-1]
    ok = (np.abs(d) <= tol) & first
    off[ok] = d[ok]
    return off


def count_at(rb, ref, a, tol=0.06):
    return int(np.isfinite(nearest_offsets(rb, np.asarray(ref) + a, tol)).sum())


def delay_candidates(rb, ref, lo=-1.2, hi=1.2, step=0.002):
    """Alignments a (rPPG beat ~ reference beat + a) that are local maxima of the 60 ms match count and reach 60 % of
    the best count, each refined by the median matched offset. Neighbouring candidates are about one beat apart.
    Returns [(a, n_matched)] sorted by a."""
    grid = np.arange(lo, hi + 1e-9, step)
    cnt = np.array([count_at(rb, ref, a) for a in grid])
    out = []; i = 0
    while i < len(grid):
        if cnt[i] >= 0.6 * cnt.max() and cnt[i] > 0:
            j = i
            while j + 1 < len(grid) and cnt[j + 1] == cnt[i]:
                j += 1
            left = cnt[i - 1] if i > 0 else -1; right = cnt[j + 1] if j + 1 < len(grid) else -1
            if cnt[i] > left and cnt[i] > right:
                a = float(grid[(i + j) // 2])
                off = nearest_offsets(rb, np.asarray(ref) + a, 0.06)
                a2 = a + (float(np.nanmedian(off)) if np.isfinite(off).any() else 0.0)
                if not any(abs(a2 - c[0]) < 0.1 for c in out):
                    out.append((a2, count_at(rb, ref, a2)))
            i = j + 1
        else:
            i += 1
    return sorted(out)
