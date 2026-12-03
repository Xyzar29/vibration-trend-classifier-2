"""Vibration trend classification and onset estimation.

Pipeline (all values in log10):
  1. Split off inactive floor readings on the largest value gap (with guards
     so a real level step is not mistaken for a floor).
  2. Rules A/B: too few active readings or too short an active span ->
     insufficient_data.
  3. Remove isolated high glitches only.
  4. Rule C: a departure only at the very end, too recent to confirm ->
     insufficient_data.
  5. Analysis series: rolling 80th percentile over 7 readings (tracks the
     high operating level through cycles, gaps and low stretches).
  6. Spike detector: a local elevation with a recovery to the pre level.
  7. Step vs sustained rise: two constant levels vs a constant followed by
     a two-segment ramp anchored at the pre level; the better SSE wins.
  8. Onsets: mid-level crossing (step), walk-back blended with the ramp
     split (rise), walk-back (spike).
"""
import json, math, os

def m(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])

def q(a, p):
    a = sorted(a)
    return a[min(len(a) - 1, int(p * len(a)))] if a else 0.0

def wb(cy, ct, s, thr):
    for i in range(s, 1, -1):
        if cy[i - 1] <= thr and cy[i - 2] <= thr:
            return i
    return None

def spike(sy, ct, cy, sig):
    mc = len(sy)
    i = 12
    while i < mc - 2:
        pre = m(sy[max(0, i - 12):i])
        if sy[i] > pre + 0.15 and sy[i + 1] > pre + 0.15:
            j = i
            while j + 1 < mc and sy[j + 1] > pre + 0.15:
                j += 1
            peak = max(sy[i:j + 1])
            nr = j - i + 1
            sr = ct[j] - ct[i]
            ok = i >= 6 and ct[i - 1] - ct[0] >= 10
            af = [sy[t] for t in range(j + 1, mc) if ct[t] - ct[j] > 7]
            rec = m(af) if len(af) >= 3 else m(sy[-max(3, mc // 6):])
            gap = ct[i] - ct[i - 1] if i > 0 else 0.0
            if (ok and nr >= 3 and sr >= 1.5 and peak - pre > 0.20
                    and rec - pre < 0.25 and peak - rec > 0.15):
                if gap >= 3.0 and peak - pre < 0.30 and sr < 4.0:
                    i = j + 1
                    continue
                th = pre + max(0.04, 1.5 * sig)
                oi = wb(cy, ct, i, th)
                if oi is None:
                    oi = i
                return 'spike_recovery', (0.5 * (ct[oi - 1] + ct[oi]) if oi > 0 else ct[0])
            i = j + 1
        else:
            i += 1
    return None

def tail(at, cy, ct):
    if len(cy) < 8:
        return 'no_change', None
    base = m(cy[:-6])
    k = 0
    while k < len(cy) and cy[len(cy) - 1 - k] > base + 0.20:
        k += 1
    if k < 2 or k > 12:
        return 'no_change', None
    tl = cy[len(cy) - k:]
    if tl[-1] < tl[0] - 0.15 or tl[-1] < base + 0.14:
        return 'no_change', None
    lv = m(tl)
    pre = cy[:-k]
    for j in range(max(1, len(pre) - 5)):
        w = pre[j:j + 6]
        if len(w) >= 6 and abs(m(w) - lv) < 0.10:
            return 'no_change', None
    tf = ct[len(ct) - k]
    tp = None
    for tt in at:
        if tt < tf:
            tp = tt
        else:
            break
    if tp is None:
        return 'no_change', None
    if at[-1] - 0.5 * (tp + tf) < 7:
        return 'insufficient_data', None
    return 'no_change', None

def classify(t, v):
    n = len(t)
    y = [math.log10(x) for x in v]
    # floor split on the largest log gap
    ys = sorted(y)
    bg = 0.0
    bk = -1
    for k in range(n - 1):
        g = ys[k + 1] - ys[k]
        if g > bg:
            bg, bk = g, k
    act = list(range(n))
    if bg >= 0.30:
        th = 0.5 * (ys[bk] + ys[bk + 1])
        lo = [i for i in range(n) if y[i] < th]
        hi = [i for i in range(n) if y[i] >= th]
        dj = t[lo[-1]] < t[hi[0]] or t[hi[-1]] < t[lo[0]]
        hs = t[hi[-1]] - t[hi[0]]
        ls = t[lo[-1]] - t[lo[0]]
        dn = (len(hi) / max(hs, 1e-9)) / (len(lo) / max(ls, 1e-9))
        lm = m([t[i] for i in lo])
        hm = m([t[i] for i in hi])
        fa = sum(1 for i in lo if t[i] > hm) / max(1, len(lo))
        fb = sum(1 for i in hi if t[i] < lm) / max(1, len(hi))
        step = (lm < hm and fa < 0.15 and fb < 0.15 and hs >= 14 and len(hi) >= 15
                and ls >= 14 and len(lo) >= 15 and dn < 2.5 and bg < 1.0)
        fl = False
        if step or len(hi) < 5:
            fl = False
        elif bg >= 0.55:
            fl = True
        elif len(lo) > 0.6 * n:
            fl = False
        elif dj:
            fl = dn > 3.0
        else:
            fl = not (hs < 14 and t[lo[0]] < t[hi[0]] and t[lo[-1]] > t[hi[-1]])
        if fl:
            fs = set(lo)
            act = [i for i in range(n) if i not in fs]
    # rules A / B
    if len(act) < 15 or t[act[-1]] - t[act[0]] < 14:
        return 'insufficient_data', None
    # deglitch: high outliers only
    ay = [y[i] for i in act]
    at = [t[i] for i in act]
    mm = len(act)
    keep = [True] * mm
    for i in range(mm):
        nb = [ay[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < mm]
        if len(nb) >= 2:
            md = m(nb)
            if ay[i] - md > 0.45 and max(nb) - min(nb) < 0.35:
                keep[i] = False
    ct = [at[i] for i in range(mm) if keep[i]]
    cy = [ay[i] for i in range(mm) if keep[i]]
    mc = len(ct)
    # rule C
    c = tail(at, cy, ct)
    if c[0] == 'insufficient_data':
        return c
    # analysis series: rolling 80th percentile, window 7
    sy = [q(cy[max(0, i - 3):min(mc, i + 4)], 0.80) for i in range(mc)]
    df = [abs(sy[i + 1] - sy[i]) for i in range(mc - 1)]
    sig = m(df) / 0.6745 / math.sqrt(2) if df else 0.03
    sig = max(sig, 0.008)
    D = max(0.06, 3.0 * sig)
    sp = spike(sy, ct, cy, sig)
    if sp is not None:
        return sp
    # prefix sums for the two model fits
    P1 = [0.0]
    P2 = [0.0]
    PT = [0.0]
    PT2 = [0.0]
    PTY = [0.0]
    for i in range(mc):
        P1.append(P1[-1] + sy[i])
        P2.append(P2[-1] + sy[i] * sy[i])
        PT.append(PT[-1] + ct[i])
        PT2.append(PT2[-1] + ct[i] * ct[i])
        PTY.append(PTY[-1] + ct[i] * sy[i])

    def sc(a, b):
        c = b - a
        if c <= 0:
            return 0.0
        s = P1[b] - P1[a]
        return (P2[b] - P2[a]) - s * s / c

    def ramp(a, b, pm, t0):
        # two-segment ramp anchored at pm at t0, knot at the post midpoint
        c = b - a
        if c <= 3:
            return sc(a, b)
        tm = 0.5 * (ct[a] + ct[b - 1])
        km = a
        while km < b and ct[km] < tm:
            km += 1
        if km <= a + 1 or km >= b - 1:
            return sc(a, b)
        d = tm - t0
        def ss(x, z):
            return (PT[z] - PT[x], PT2[z] - PT2[x], PTY[z] - PTY[x], P1[z] - P1[x])
        s1, t1, y1, m1 = ss(a, km)
        s2, t2, y2, m2 = ss(km, b)
        n1, n2 = km - a, b - km
        suu = (t1 - 2 * t0 * s1 + n1 * t0 * t0) + n2 * d * d
        sww = t2 - 2 * tm * s2 + n2 * tm * tm
        suw = d * (s2 - n2 * tm)
        suy = (y1 - t0 * m1 - pm * s1 + n1 * pm * t0) + d * (m2 - n2 * pm)
        swy = y2 - tm * m2 - pm * s2 + n2 * pm * tm
        syy = (P2[b] - P2[a]) - 2 * pm * (P1[b] - P1[a]) + c * pm * pm
        if suu <= 1e-9 or sww <= 1e-9:
            return sc(a, b)
        det = suu * sww - suw * suw
        if det <= 1e-12:
            return sc(a, b)
        b1 = (sww * suy - suw * swy) / det
        b2 = (suu * swy - suw * suy) / det
        if b1 <= 0 or b2 <= 0:
            return sc(a, b)
        return max(0.0, syy - b1 * suy - b2 * swy)

    null = sc(0, mc)
    bs = None
    br = None
    for k in range(mc):
        if k < 6 or mc - k < 7:
            continue
        if ct[k - 1] - ct[0] < 10 or ct[-1] - ct[k] < 14:
            continue
        if m(sy[k:]) <= m(sy[:k]):
            continue
        s1 = sc(0, k) + sc(k, mc)
        s2 = sc(0, k) + ramp(k, mc, P1[k] / k, ct[k])
        if bs is None or s1 < bs[0]:
            bs = (s1, k)
        if br is None or s2 < br[0]:
            br = (s2, k)
    if bs is None:
        return 'no_change', None
    if null - min(bs[0], br[0]) <= max(9 * sig * sig, 0.02):
        return 'no_change', None
    ks = bs[1]
    if m(sy[ks:]) - m(sy[:ks]) <= D:
        return 'no_change', None
    rise = br[0] < bs[0] - max(6 * sig * sig, 0.005)
    lab = 'sustained_rise' if rise else 'step_stable'
    k = ks
    pre = m(sy[:k])
    if lab == 'step_stable':
        post = sy[k:]
        pl = m(post[len(post) // 5:]) if len(post) >= 5 else m(post)
        mid = 0.5 * (pre + pl)
        on = None
        for i in range(max(1, k - 4), mc):
            if cy[i - 1] < mid <= cy[i]:
                on = 0.5 * (ct[i - 1] + ct[i])
                break
        if on is None:
            on = 0.5 * (ct[k - 1] + ct[k])
    else:
        kr = br[1]
        p25 = q(sy[:kr], 0.25) if kr >= 6 else q(sy[:k], 0.25)
        th = p25 + max(0.04, 1.5 * sig)
        oi = wb(cy, ct, k, th)
        if oi is None:
            oi = k
        w = 0.5 * (ct[oi - 1] + ct[oi]) if oi > 0 else ct[0]
        r = 0.5 * (ct[kr - 1] + ct[kr]) if kr > 0 else ct[0]
        on = 0.75 * w + 0.25 * r
    return lab, min(max(on, t[0]), t[-1])

def main():
    inp = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out, exist_ok=True)
    for f in sorted(os.listdir(inp)):
        if not f.endswith('.in'):
            continue
        d = json.load(open(os.path.join(inp, f)))
        lab, on = classify(d['timestamps'], d['values'])
        with open(os.path.join(out, f[:-3] + '.out'), 'w') as fh:
            fh.write(json.dumps({'label': lab, 'onset_time': on}) + '\n')

if __name__ == '__main__':
    main()
