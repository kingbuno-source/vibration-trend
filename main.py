"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
  {"timestamps": [...], "values": [...]}   elapsed days, positive amplitudes
Writes one JSON line per matching .out file in MAKEFUN_OUTPUT_DIR:
  {"label": <one of five labels>, "onset_time": <days | null>}

Method (log10 domain, standard library only, fully deterministic):
  1. Split off low "floor" readings logged while the machine is inactive
     (a large gap in the sorted log-values), unless the split would just
     be a genuine step between two active levels.
  2. Drop isolated glitches (a reading far from both neighbours, whose
     value does not recur nearby).
  3. Track the active level with a rolling window: when the window's
     values form two modes (recurring operating levels) take the upper
     mode's median, else the median.  This follows the active level
     through recurring levels, cycles and heavy-tailed noise.
  4. Find level jumps in that series by recursive best-split.
  5. Apply the brief's rules A/B/C for insufficient_data, then classify
     the jumps: a jump that later returns most of the way to baseline is
     a spike, a jump after which the level keeps climbing is a sustained
     rise, otherwise a step.  Onset is refined on the raw readings near
     the jump (for a rise, from where the level's slope turns up).
"""

import bisect
import json
import math
import os

# Tunables (log10 units unless noted).
FLOOR_GAP = 0.5        # min log gap separating floor from active readings
FLOOR_RATIO = 0.35     # floor max must be below this x active median
STEP_RATIO = 0.22      # separated split with ratio above this is a step
JUMP_GATE = 0.07       # min log level jump that counts as a change (~17%)
GLITCH_DEV = 0.45      # log deviation from both neighbours = glitch
RECOVER_FRAC = 0.55    # fraction of a jump undone that counts as recovery
RISE_POST = 0.10       # log climb after a jump that means "still rising"
TAIL_ELEV = 0.12       # log elevation of a tail departure (rule C)
MODE_GAP = 0.20        # log gap between two operating modes in a window


def med(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def floor_split(ts, ys):
    """Indices of low inactive ("floor") readings, or None.

    The floor shows as a large gap in the sorted log-values.  A genuine
    step can show a similar gap, so a split whose two clusters are
    cleanly separated in time, whose upper cluster is long and well
    sampled, whose levels are close, and whose sampling densities match
    is treated as a step instead and left alone.
    """
    n = len(ys)
    order = sorted(range(n), key=lambda i: ys[i])
    sy = [ys[i] for i in order]
    best = None
    for k in range(2, n - 3):
        if k >= 0.7 * n:
            break
        g = sy[k] - sy[k - 1]
        if best is None or g > best[0]:
            best = (g, k)
    if best is None:
        return None
    g, k = best
    if g < FLOOR_GAP:
        return None
    low_max = sy[k - 1]
    up_med = med(sy[k:])
    if low_max > up_med - math.log10(1.0 / FLOOR_RATIO):
        return None
    low = set(order[:k])
    t_lo = sorted(ts[i] for i in low)
    t_up = sorted(ts[i] for i in range(n) if i not in low)
    separated = max(t_lo) < min(t_up) or max(t_up) < min(t_lo)
    if separated and len(t_up) >= 15 and (max(t_up) - min(t_up)) >= 14:
        ratio = 10.0 ** (low_max - up_med)
        if ratio > STEP_RATIO:
            glo = med([b - a for a, b in zip(t_lo, t_lo[1:])]) if len(t_lo) > 2 \
                else (max(t_lo) - min(t_lo)) or 1.0
            gup = med([b - a for a, b in zip(t_up, t_up[1:])]) if len(t_up) > 2 \
                else (max(t_up) - min(t_up)) or 1.0
            if glo <= 3.0 * max(gup, 1e-9):
                return None  # a step, not a floor
    return low


def glitches(ts, ys):
    """Indices whose log value is far from both neighbours and not recurring."""
    n = len(ys)
    bad = set()
    for i in range(n):
        left = [ys[j] for j in range(max(0, i - 3), i)]
        right = [ys[j] for j in range(i + 1, min(n, i + 4))]
        near = []
        if left:
            near.append(abs(ys[i] - med(left)))
        if right:
            near.append(abs(ys[i] - med(right)))
        if near and min(near) > GLITCH_DEV:
            close = min([abs(ys[i] - ys[j])
                         for j in range(max(0, i - 6), min(n, i + 7)) if j != i]
                        or [9.0])
            if close > 0.20:
                bad.add(i)
    return bad


def level_series(ts, ys):
    """Rolling active level at each reading time.

    Window half-width adapts to density (about ten readings per window).
    When the window's values are bimodal, the upper mode's median is the
    active level; otherwise the median.  Median-of-5 smoothed.
    """
    n = len(ts)
    span = ts[-1] - ts[0]
    dens = n / max(span, 1e-9)
    h = min(7.0, max(1.0, 5.0 / max(dens, 1e-9)))
    win = []
    lev = [0.0] * n
    lo = 0
    hi = 0
    for i in range(n):
        t = ts[i]
        while hi < n and ts[hi] <= t + h:
            bisect.insort(win, ys[hi])
            hi += 1
        while lo < i and ts[lo] < t - h:
            j = bisect.bisect_left(win, ys[lo])
            del win[j]
            lo += 1
        m = len(win)
        if m == 0:
            lev[i] = ys[i]
            continue
        bg = 0.0
        bk = -1
        for k in range(1, m):
            g = win[k] - win[k - 1]
            if g > bg:
                bg = g
                bk = k
        if bg >= MODE_GAP and bk >= 2 and m - bk >= 2 and (m - bk) >= 0.2 * m:
            lev[i] = med(win[bk:])
        else:
            lev[i] = med(win)
    out = [med(lev[max(0, i - 2):min(n, i + 3)]) for i in range(n)]
    return out, h


def prefix(ts, ys):
    W = [0.0]
    T = [0.0]
    Y = [0.0]
    TT = [0.0]
    TY = [0.0]
    Y2 = [0.0]
    for t, y in zip(ts, ys):
        W.append(W[-1] + 1.0)
        T.append(T[-1] + t)
        Y.append(Y[-1] + y)
        TT.append(TT[-1] + t * t)
        TY.append(TY[-1] + t * y)
        Y2.append(Y2[-1] + y * y)
    return (W, T, Y, TT, TY, Y2)


def seg_sse(P, lo, hi):
    W, T, Y, TT, TY, Y2 = P
    n = hi - lo
    if n <= 0:
        return 0.0
    s = Y[hi] - Y[lo]
    s2 = Y2[hi] - Y2[lo]
    return max(s2 - s * s / n, 0.0)


def seg_mean(P, lo, hi):
    W, T, Y, TT, TY, Y2 = P
    return (Y[hi] - Y[lo]) / max(hi - lo, 1)


def best_split(P, ts, lo, hi, gate):
    """Best single split of [lo, hi); None if the jump is too small."""
    tot = seg_sse(P, lo, hi)
    best = None
    for k in range(lo + 3, hi - 2):
        if ts[k] - ts[lo] < 1.0 or ts[hi - 1] - ts[k] < 1.0:
            continue
        red = tot - seg_sse(P, lo, k) - seg_sse(P, k, hi)
        if best is None or red > best[0]:
            best = (red, k)
    if best is None:
        return None
    _, k = best
    diff = abs(seg_mean(P, k, hi) - seg_mean(P, lo, k))
    if diff < gate:
        return None
    return k


def segment(P, ts, gate):
    """Recursive best-split segmentation; returns boundary indices."""
    bounds = []
    n = len(ts)

    def rec(lo, hi, depth):
        if depth >= 3 or hi - lo < 6 or ts[hi - 1] - ts[lo] < 8.0:
            return
        k = best_split(P, ts, lo, hi, gate)
        if k is None:
            return
        bounds.append(k)
        rec(lo, k, depth + 1)
        rec(k, hi, depth + 1)

    rec(0, n, 0)
    return sorted(bounds)


def seg_levels(P, bounds):
    pts = [0] + bounds + [len(P[0]) - 1]
    return [seg_mean(P, a, b) for a, b in zip(pts, pts[1:])]


def robust_sigma(vals):
    d = [b - a for a, b in zip(vals, vals[1:])]
    if not d:
        return 0.01
    m = med(d)
    return max(0.005, min(0.05, 1.4826 * med([abs(x - m) for x in d]) / math.sqrt(2.0)))


def refine_onset(ts, ys, tbnd, w):
    """Best two-constant split of the raw readings near tbnd; its midpoint."""
    idx = [i for i, t in enumerate(ts) if tbnd - 2 * w - 3 <= t <= tbnd + 2 * w + 3]
    if len(idx) < 4:
        c = min(range(len(ts)), key=lambda i: abs(ts[i] - tbnd))
        idx = list(range(max(0, c - 6), min(len(ts), c + 7)))
    ys_w = [ys[i] for i in idx]
    ts_w = [ts[i] for i in idx]
    pre = [0.0]
    pre2 = [0.0]
    for y in ys_w:
        pre.append(pre[-1] + y)
        pre2.append(pre2[-1] + y * y)
    m = len(ys_w)

    def sse(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s = pre[b] - pre[a]
        s2 = pre2[b] - pre2[a]
        return s2 - s * s / n

    best = None
    for s in range(2, m - 1):
        c = sse(0, s) + sse(s, m)
        if best is None or c < best[0] - 1e-12:
            best = (c, s)
    s = best[1]
    return 0.5 * (ts_w[s - 1] + ts_w[s])


def slope_onset(ts, lev):
    """First time the centred 14-day slope turns up to near its maximum.

    A rise starts where the level's slope first reaches 60% of the
    largest sustained slope, with the level still climbing afterwards.
    """
    P = prefix(ts, lev)
    W, T, Y, TT, TY, Y2 = P
    n = len(ts)
    slopes = []
    for i in range(n):
        lo = bisect.bisect_left(ts, ts[i] - 7.0)
        hi = bisect.bisect_right(ts, ts[i] + 7.0)
        if hi - lo < 4 or ts[hi - 1] - ts[lo] < 10.0:
            slopes.append(None)
            continue
        sw = hi - lo
        st = T[hi] - T[lo]
        sy = Y[hi] - Y[lo]
        stt = TT[hi] - TT[lo]
        sty = TY[hi] - TY[lo]
        det = sw * stt - st * st
        slopes.append((sw * sty - st * sy) / det if abs(det) > 1e-12 else 0.0)
    good = [s for s in slopes if s is not None]
    if not good:
        return None
    smax = max(good)
    if smax <= 0.004:
        return None
    thr = 0.6 * smax
    for i in range(n):
        if slopes[i] is None or slopes[i] < thr:
            continue
        if ts[i] - ts[0] < 10.0 or ts[-1] - ts[i] < 14.0:
            continue
        now = med([lev[k] for k in range(n) if ts[i] - 2 <= ts[k] <= ts[i] + 2])
        later = [lev[k] for k in range(n) if ts[i] + 12 <= ts[k] <= ts[i] + 16]
        if later and med(later) - now >= 0.10:
            return ts[i]
    return None


def two_piece_onset(ts, lev):
    """Breakpoint of the best continuous two-line fit (fallback)."""
    P = prefix(ts, lev)
    W, T, Y, TT, TY, Y2 = P
    n = len(ts)

    def line_fit(a, b):
        sw = W[b] - W[a]
        st = T[b] - T[a]
        sy = Y[b] - Y[a]
        stt = TT[b] - TT[a]
        sty = TY[b] - TY[a]
        det = sw * stt - st * st
        if abs(det) < 1e-12 or sw <= 0:
            return (sy / sw if sw else 0.0), 0.0, 0.0
        slope = (sw * sty - st * sy) / det
        icept = (sy - slope * st) / sw
        sse = (Y2[b] - Y2[a]) - 2 * icept * sy - 2 * slope * sty \
            + sw * icept * icept + 2 * icept * slope * st + slope * slope * stt
        return icept, slope, max(sse, 0.0)

    best = None
    for b in range(3, n - 2):
        tau = ts[b]
        if tau - ts[0] < 10.0 or ts[-1] - tau < 14.0:
            continue
        icept, spre, sse_pre = line_fit(0, b)
        c = icept + spre * tau
        sw = W[n] - W[b]
        st = T[n] - T[b]
        sy = Y[n] - Y[b]
        stt = TT[n] - TT[b]
        sty = TY[n] - TY[b]
        sy2 = Y2[n] - Y2[b]
        num = (sty - tau * sy) - c * (st - tau * sw)
        den = stt - 2 * tau * st + tau * tau * sw
        if den <= 1e-12:
            continue
        s = num / den
        if s <= spre + 0.003:
            continue
        sse_post = sy2 - 2 * c * sy - 2 * s * (sty - tau * sy) \
            + sw * c * c + 2 * c * s * (st - tau * sw) + s * s * den
        tot = sse_pre + max(sse_post, 0.0)
        if best is None or tot < best[0]:
            best = (tot, tau)
    return best[1] if best else None


def rule_c(ts_a, ts_s, ys_s):
    """Tail-only departure (rule C): 2-5 elevated readings at the very end.

    ts_a: all active times (glitches included); ts_s/ys_s: shape series.
    """
    if len(ys_s) < 8:
        return False
    base = med(ys_s[:-5]) if len(ys_s) > 5 else med(ys_s)
    for k in range(2, 6):
        tail = ys_s[-k:]
        if len(tail) < 2:
            continue
        if med(tail) < base + TAIL_ELEV:
            continue
        if min(tail) < base + 0.08:
            continue  # not a consistent elevation (decays / lone glitch)
        t_first = ts_s[-k]
        pre = [t for t in ts_a if t < t_first]
        if not pre:
            continue
        mid = 0.5 * (pre[-1] + t_first)
        if ts_a[-1] - mid < 7.0:
            return True
    return False


def classify(ts, vs):
    n = len(ts)
    ys = [math.log10(v) for v in vs]

    low = floor_split(ts, ys)
    act = [(t, y) for i, (t, y) in enumerate(zip(ts, ys))
           if low is None or i not in low]
    ta = [t for t, _ in act]
    # Rules A / B take precedence over shape.
    if len(act) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    bad = glitches(ta, [y for _, y in act])
    shape = [(t, y) for i, (t, y) in enumerate(act) if i not in bad]
    if len(shape) < 8:
        shape = act
    ts_s = [t for t, _ in shape]
    ys_s = [y for _, y in shape]

    lev, h = level_series(ts_s, ys_s)
    P = prefix(ts_s, lev)
    sigma = robust_sigma(lev)
    gate = max(JUMP_GATE, min(4.0 * sigma, 0.12))
    bounds = segment(P, ts_s, gate)
    levels = seg_levels(P, bounds)
    # Merge adjacent segments whose levels barely differ.
    merged_b = []
    merged_l = [levels[0]]
    for j, b in enumerate(bounds):
        if abs(levels[j + 1] - merged_l[-1]) < 0.04:
            merged_l[-1] = seg_mean(P, 0 if not merged_b else merged_b[-1],
                                    bounds[j + 1] if j + 1 < len(bounds) else len(ts_s))
            continue
        merged_b.append(b)
        merged_l.append(levels[j + 1])
    bounds, levels = merged_b, merged_l

    # Sustained segments (long enough to be a real regime).
    seg_span = []
    pts = [0] + bounds + [len(ts_s)]
    for a, b in zip(pts, pts[1:]):
        seg_span.append((ts_s[b - 1] - ts_s[a] if b > a else 0.0, b - a))

    def group(t_edge, before):
        g = [t for t in ta if (t < t_edge if before else t >= t_edge)]
        return len(g), (max(g) - min(g) if len(g) > 1 else 0.0)

    cands = []
    for j, b in enumerate(bounds):
        jump = levels[j + 1] - levels[j]
        if jump >= gate:
            cands.append((jump, 0.5 * (ts_s[b - 1] + ts_s[b]), j))
    cands.sort(key=lambda c: -c[0])

    tail_fail = False
    for jump, tbnd, j in cands:
        nb, sb = group(tbnd, True)
        na, sa = group(tbnd, False)
        if nb < 6 or sb < 10.0:
            continue  # too little before it: a transient, not a change
        if na < 7 or sa < 14.0:
            tail_fail = True
            continue
        # The new level must beat every earlier sustained regime:
        # otherwise this is just a recovery from a brief dip.
        earlier = [levels[k] for k in range(j)
                   if seg_span[k][0] >= 10.0 and seg_span[k][1] >= 6]
        if earlier and levels[j + 1] - max(earlier) < 0.5 * gate:
            continue
        # Confirmed change at this boundary.
        pre_level = levels[j]
        # Spike: a later segment returns most of the way to baseline.
        # The elevated stretch is judged on the raw readings (the level
        # series smears boundaries by its window), not on segment spans.
        for m in range(j + 1, len(levels) - 1):
            if levels[m + 1] <= pre_level + (1.0 - RECOVER_FRAC) * jump:
                t_up0 = 0.5 * (ts_s[bounds[j] - 1] + ts_s[bounds[j]])
                t_dn = 0.5 * (ts_s[bounds[m] - 1] + ts_s[bounds[m]])
                high = [(t, y) for t, y in shape
                        if t_up0 - 2 <= t < t_dn + 2
                        and y >= pre_level + 0.5 * jump]
                rec = [y for t, y in shape if t >= t_dn]
                if len(high) >= 3 and high[-1][0] - high[0][0] >= 2.0 \
                        and len(rec) >= 7 \
                        and med(rec) <= pre_level + (1.0 - RECOVER_FRAC) * jump:
                    return "spike_recovery", refine_onset(ts_s, ys_s, t_up0, h)
        # Rise: the level keeps climbing well after the jump.  Compare the
        # plateau just after the transition settles with the level at the
        # end (segment means straddle a ramp, so use the level series).
        # A second, clearly later upward jump also means a rising trend.
        early = [lev[k] for k in range(len(ts_s))
                 if tbnd + 2 <= ts_s[k] <= tbnd + 8]
        late = [lev[k] for k in range(len(ts_s))
                if max(tbnd + 10, ts_s[-1] - 8) <= ts_s[k] <= ts_s[-1]]
        rising = False
        if len(early) >= 3 and len(late) >= 3:
            # A rise keeps climbing through the end; a step's overshoot
            # settles back, so the end must also beat the post middle.
            span = ts_s[-1] - tbnd
            mid = [lev[k] for k in range(len(ts_s))
                   if tbnd + span / 2 - 4 <= ts_s[k] <= tbnd + span / 2 + 4]
            rising = med(late) - med(early) >= RISE_POST \
                and (not mid or med(late) - med(mid) >= 0.03)
        elif post[-1] - post[0] >= RISE_POST:
            rising = True
        if not rising and any(
                levels[k + 1] - levels[k] >= gate
                and 0.5 * (ts_s[bounds[k] - 1] + ts_s[bounds[k]]) >= tbnd + 10.0
                for k in range(j + 1, len(levels) - 1)):
            rising = True
        if rising:
            on = slope_onset(ts_s, lev)
            if on is None:
                on = two_piece_onset(ts_s, lev)
            if on is None:
                on = refine_onset(ts_s, ys_s, tbnd, h)
            return "sustained_rise", on
        return "step_stable", refine_onset(ts_s, ys_s, tbnd, h)

    # No confirmed change: rule C tail departure, else no change.
    if tail_fail or rule_c(ta, ts_s, ys_s):
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        ts = [float(t) for t in data["timestamps"]]
        vs = [float(v) for v in data["values"]]
        label, onset = classify(ts, vs)
        if onset is not None:
            onset = min(max(onset, ts[0]), ts[-1])
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
