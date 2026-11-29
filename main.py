"""Vibration trend classification and onset estimation (stdlib only).

Work in log10 amplitude, where steps and rises are additive: drop
inactive floor readings (largest gap in sorted log values), drop
isolated glitches, apply the insufficient-data rules, then scan
change points on time-binned medians fitting step / rising / spike
shapes with a robust L1 cost.  A tail-only departure is rule C
(insufficient data); otherwise no_change.
"""
import json, math, os
from statistics import median as med

THR = 0.05  # a genuine level change is at least ~12% in amplitude:
# dev evidence: an abrupt 8% step is no_change, a 17% step is a step.


def active(ts, vs):
    """Active (t, v) with low floor readings removed."""
    n = len(vs)
    if not n:
        return [], []
    lg = sorted(math.log10(v) for v in vs)
    bg, bi = 0.0, -1
    for i in range(n - 1):
        if lg[i + 1] - lg[i] > bg:
            bg, bi = lg[i + 1] - lg[i], i
    if bi >= 0 and bg >= 0.15 and 10 ** med(lg[:bi + 1]) < 0.14 \
            and 10 ** lg[bi] < 0.5:
        # Cut midway across the gap (log space) so the largest floor
        # reading itself never passes the cut by rounding.
        cut = (lg[bi] + lg[bi + 1]) / 2
        keep = [(t, v) for t, v in zip(ts, vs) if math.log10(v) > cut]
        if keep:
            return [k[0] for k in keep], [k[1] for k in keep]
    keep = [(t, v) for t, v in zip(ts, vs) if v >= 0.15]
    if keep:
        return [k[0] for k in keep], [k[1] for k in keep]
    return list(ts), list(vs)


def deglitch(ts, ys):
    """Drop isolated readings deviating strongly from both neighbours."""
    kt, ky = [], []
    for i, y in enumerate(ys):
        left, right = ys[max(0, i - 3):i], ys[i + 1:i + 4]
        bad = False
        if len(left) >= 2 and len(right) >= 2:
            dl, dr = y - med(left), y - med(right)
            bad = dl * dr > 0 and abs(dl) > 0.28 and abs(dr) > 0.28
        elif left or right:
            bad = abs(y - med(left + right)) > 0.35
        if not bad:
            kt.append(ts[i])
            ky.append(y)
    return kt, ky


def bins(ts, ys):
    """Equal-count time bins: (median time, median log value)."""
    size = max(3, len(ys) // 36)
    return ([med(ts[i:i + size]) for i in range(0, len(ys), size)],
            [med(ys[i:i + size]) for i in range(0, len(ys), size)])


def l1(vals, level):
    return sum(abs(v - level) for v in vals)


def line(xs, ys):
    """Least-squares line: (intercept, slope)."""
    n, mx, my = len(xs), sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if not sxx:
        return my, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def anchor(bt, by, k, pm):
    """L1 cost of a rise line anchored at the pre level at split k."""
    xs, post = bt[k:], by[k:]
    x0 = xs[0]
    num = sum((x - x0) * (y - pm) for x, y in zip(xs, post))
    den = sum((x - x0) ** 2 for x in xs)
    s = max(0.0, num / den) if den > 0 else 0.0
    return l1(by[:k], pm) + sum(abs(y - (pm + s * (x - x0)))
                                for x, y in zip(xs, post))


def scan(bt, by):
    """Best (cost, kind, k) over splits on binned medians."""
    b, best = len(by), (l1(by, med(by)), "none", 0)
    for k in range(3, b - 3):
        pre, post, pm = by[:k], by[k:], med(by[:k])
        c = l1(pre, pm) + l1(post, med(post))
        if c < best[0]:
            best = (c, "step", k)
        a, slope = line(bt[k:], post)
        if slope > 0:
            c = l1(pre, pm) + sum(abs(y - (a + slope * x))
                                  for x, y in zip(bt[k:], post))
            if c + 0.02 * len(post) < best[0]:
                best = (c + 0.02 * len(post), "rise", k)
        # Anchored rise: the post line starts at the pre level at the
        # onset.  A gradual rise departs slowly, so an unanchored fit
        # keeps pushing the split late; anchoring pulls it back.
        c = anchor(bt, by, k, pm)
        if c + 0.02 * len(post) < best[0]:
            best = (c + 0.02 * len(post), "rise", k)
    return best


def spike(at, ct, cy, bt, by):
    """Bin split k of a spike (elevation, then recovery), or None.

    The step scan dilutes a short spike (its post median is near
    baseline), so spikes get their own pass.  The onset bin itself
    must be elevated, so a window merely containing the spike cannot
    pull the onset early.
    """
    b = len(by)
    if b < 10:
        return None
    late, best = med(by[-max(3, b // 4):]), None
    for k in range(3, b - 4):
        pre = med(by[:k])
        if by[k] <= pre + 0.08:
            continue
        dp, dl = max(by[k:k + 3]) - pre, late - pre
        if dp <= 0.15 or dl >= 0.5 * dp or dp - dl <= 0.10:
            continue
        # Elevated readings near the onset: >= 5, over >= 3 days, one
        # contiguous stretch (not scattered cycle peaks), clearly
        # elevated median.  Window starts a few days before the bin's
        # median time: a bin's readings straddle it.
        et = [t for i, t in enumerate(ct)
              if bt[k] - 3 <= t <= bt[k] + 14 and cy[i] > pre + 0.06]
        ev = [cy[i] for i, t in enumerate(ct)
              if bt[k] - 3 <= t <= bt[k] + 14 and cy[i] > pre + 0.06]
        if len(ev) < 5 or med(ev) - pre <= 0.10 or et[-1] - et[0] < 3:
            continue
        if any(et[i + 1] - et[i] > 3.5 for i in range(len(et) - 1)):
            continue
        if bt[-1] - bt[k] < 14:  # recovery must be observed
            continue
        on = bt[k]
        pn = sum(1 for t in at if t < on)
        qn = sum(1 for t in at if t >= on)
        if pn < 6 or qn < 7 or on - at[0] < 10 or at[-1] - on < 14:
            continue
        if best is None or dp - dl > best[0]:
            best = (dp - dl, k)
    return best[1] if best else None


def anchored(bt, by, kmax):
    """Best anchored-rise (cost, k) for splits below kmax."""
    best = (float("inf"), 0)
    for k in range(3, min(kmax, len(by) - 3)):
        c = anchor(bt, by, k, med(by[:k]))
        if c < best[0]:
            best = (c, k)
    return best


def refine(ct, cy, k, bt, pre, d):
    """First reading whose following window sits clearly above the last."""
    lo, hi = bt[max(0, k - 1)], bt[min(len(bt) - 1, k + 1)]
    cand = [i for i, t in enumerate(ct) if lo - 7 <= t <= hi + 7]
    if not cand:
        return bt[k]
    thr = pre + 0.5 * max(d, THR)
    for i in cand:
        nxt, prv = cy[i:i + 5], cy[max(0, i - 5):i]
        if len(nxt) >= 3 and len(prv) >= 3 and med(nxt[:3]) > thr \
                and med(nxt) > thr:
            return ct[0] if i == 0 else (ct[i - 1] + ct[i]) / 2
    j = cand[len(cand) // 2]
    return ct[j] if j == 0 else (ct[j - 1] + ct[j]) / 2


def tail(at, ct, cy):
    """Rule C: a clear upward departure only in the last 2-5 readings,
    spanning under 7 days, is insufficient data.  Else no_change."""
    m = len(cy)
    if m < 20:
        return "no_change", None
    for k in (2, 3, 4, 5):
        tl = cy[m - k:]
        base = med(cy[max(0, m - k - 10):m - k])  # local pre-tail level
        if med(tl) - base < 0.08 or min(tl) - base < 0.02:
            continue
        # Times use the full active series (before glitch removal).
        st = ct[m - k]
        lp = max([t for t in at if t < st], default=at[0])
        ft = min([t for t in at if t >= st], default=st)
        if at[-1] - (lp + ft) / 2 >= 7:
            continue
        # A return to an earlier high regime is not rule C.
        if any(abs(med(cy[j:j + 3]) - med(tl)) < 0.05
               for j in range(max(1, m - k - 3))):
            continue
        # A decaying tail is a restart transient, not rule C.
        if med(tl[-2:]) < med(tl[:2]) - 0.15:
            continue
        return "insufficient_data", None
    return "no_change", None


def classify(ts, vs):
    at, av = active(ts, vs)
    if len(at) < 15 or (len(at) >= 2 and at[-1] - at[0] < 14):
        return "insufficient_data", None  # rules A / B (glitches count)
    ct, cy = deglitch(at, [math.log10(v) for v in av])
    if len(ct) < 15 or ct[-1] - ct[0] < 14:
        return "insufficient_data", None
    bt, by = bins(ct, cy)
    sk = spike(at, ct, cy, bt, by)  # spikes first: step scan dilutes them
    if sk is not None:
        pre = med(by[:sk])
        return "spike_recovery", refine(ct, cy, sk, bt, pre,
                                        max(by[sk:sk + 3]) - pre)
    cost, kind, k = scan(bt, by)
    if kind == "none" or cost > 0.90 * l1(by, med(by)):
        return tail(at, ct, cy)
    if kind == "step":
        # A step whose post part keeps rising is really a rise whose
        # first stage the scan absorbed into the pre part: re-scan for
        # an anchored rise starting earlier, then walk back while two
        # consecutive 3-bin windows stay above the early level.
        if med(by[-max(3, len(by) // 4):]) - med(by[k:k + 3]) > 0.04:
            ac, ak = anchored(bt, by, k)
            if ak and ac <= cost * 2.0:
                kind, k = "rise", ak
                lv = med(by[:3])
                for j in range(3, ak):
                    if med(by[j:j + 3]) > lv + 0.03 and \
                            med(by[j + 3:j + 6]) > lv + 0.03:
                        k = j
                        break
    pre, post = med(by[:k]), by[k:]
    late = med(by[-max(3, len(by) // 4):])
    early = med(by[k:k + 3])
    peak = max((med(by[j:j + 3]) for j in range(k, len(by) - 2)),
               default=med(post))
    dl, dp, dpo = late - pre, peak - pre, med(post) - pre
    _, slope = line(bt[k:], post)
    rise = slope * (bt[-1] - bt[k]) if slope > 0 else 0.0
    on = bt[k]
    pn = sum(1 for t in at if t < on)
    qn = sum(1 for t in at if t >= on)
    if not (pn >= 6 and on - at[0] >= 10 and qn >= 7
            and at[-1] - on >= 14):  # confirmed-change gates
        return tail(at, ct, cy)
    # Adaptive bar: in a series whose own bins swing (cycles), a small
    # apparent shift is just the cycle.  Clear the absolute bar and
    # 1.5x the pre segment's bin scatter.
    sg = 1.4826 * med([abs(y - pre) for y in by[:k]]) if k >= 4 else 0.0
    tc = max(THR, 1.5 * sg)
    label = None
    if dp > tc and dl < 0.5 * dp and dp - dl > 0.10:
        label = "spike_recovery"  # elevated, then mostly recovered
    elif rise > 0.07 and dl > tc and dl > (early - pre) + 0.04:
        label = "sustained_rise"
    elif dl > tc and dpo > tc:
        label = "step_stable"
    if label is None:
        return tail(at, ct, cy)
    if kind == "rise":
        # A gradual rise's first readings are barely elevated, so a
        # threshold crossing lands late: use the scan bin's edge.
        size = max(3, len(cy) // 36)
        idx = k * size
        onset = (ct[idx - 1] + ct[idx]) / 2 if 0 < idx < len(ct) else bt[k]
    else:
        onset = refine(ct, cy, k, bt, pre, dpo)
    return label, onset


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(ind, name), encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = classify(data["timestamps"], data["values"])
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            onset = data["timestamps"][0] if onset is None else onset
            onset = min(max(onset, data["timestamps"][0]),
                        data["timestamps"][-1])
        else:
            onset = None
        with open(os.path.join(outd, name[:-3] + ".out"),
                  "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
