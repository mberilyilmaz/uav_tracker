"""Sentetik manevralı-UAV senaryosunda takipci karsilastirmasi (ablasyon)."""
import numpy as np, json, time, sys
from scipy.optimize import linear_sum_assignment
from tracker import Tracker, iou_matrix

def make_sequence(seed, T=300, n=3, W=1280, H=720):
    rng = np.random.default_rng(seed)
    p = rng.uniform([300, 200], [980, 520], (n, 2)); ang = rng.uniform(0, 2 * np.pi, n)
    v = np.stack([np.cos(ang), np.sin(ang)], 1) * rng.uniform(3, 6, (n, 1)); a = np.zeros((n, 2))
    base = rng.uniform(18, 36, n); asp = rng.uniform(1.0, 1.6, n); ph = rng.uniform(0, 6.28, n); ls = np.zeros(n)
    cam = np.zeros(2); drop = np.zeros(n, int); center = np.array([W / 2, H / 2])
    gt, dets, egos = [], [], []
    for t in range(T):
        a = 0.92 * a + rng.normal(0, 0.35, (n, 2)) + 0.003 * (center - p)
        v = v + a; sp = np.linalg.norm(v, axis=1, keepdims=True); v = np.where(sp > 10, v / sp * 10, v)
        p = p + v
        for k in range(n):
            if p[k, 0] < 50 or p[k, 0] > W - 50: v[k, 0] *= -1
            if p[k, 1] < 50 or p[k, 1] > H - 50: v[k, 1] *= -1
        ls = np.clip(ls + rng.normal(0, 0.01, n), -0.4, 0.4)
        h = base * np.exp(ls); w = h * asp * (1 + 0.15 * np.sin(0.2 * t + ph))
        prev = cam.copy(); cam = cam + rng.normal(0, 1.5, 2)
        if rng.random() < 0.04: cam = cam + rng.normal(0, 10, 2)
        ego = -(cam - prev)
        egos.append(ego + rng.normal(0, 1.0, 2) if t > 0 else None)   # tahmini ego-hareket (gurultulu)
        img = p - cam
        g, db, ds = [], [], []
        for k in range(n):
            g.append((k, np.array([img[k, 0] - w[k] / 2, img[k, 1] - h[k] / 2, img[k, 0] + w[k] / 2, img[k, 1] + h[k] / 2])))
            if drop[k] > 0: drop[k] -= 1; continue
            if rng.random() < 0.012: drop[k] = rng.integers(5, 17); continue
            if rng.random() < 0.08: continue
            bad = rng.random() < 0.25
            sc = rng.beta(3, 4) if bad else rng.beta(8, 2); m = 2.2 if bad else 1.0
            cx = img[k, 0] + rng.normal(0, 0.10 * h[k] * m); cy = img[k, 1] + rng.normal(0, 0.10 * h[k] * m)
            ww = w[k] * (1 + rng.normal(0, 0.08 * m)); hh = h[k] * (1 + rng.normal(0, 0.08 * m))
            db.append([cx - ww / 2, cy - hh / 2, cx + ww / 2, cy + hh / 2]); ds.append(sc)
        for _ in range(rng.poisson(0.5)):
            cx, cy = rng.uniform(0, W), rng.uniform(0, H); s = rng.uniform(12, 40)
            db.append([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2]); ds.append(rng.uniform(0.1, 0.75))
        gt.append(g); dets.append((np.array(db).reshape(-1, 4), np.array(ds)))
    return gt, dets, egos

def evaluate(gt, out, thr=0.3):
    last = {}; fn = fp = idsw = tot = 0; ious = []
    for g, h in zip(gt, out):
        gid = [x[0] for x in g]; gb = np.array([x[1] for x in g]).reshape(-1, 4)
        hid = [x[0] for x in h]; hb = np.array([x[1] for x in h]).reshape(-1, 4)
        tot += len(gid); I = iou_matrix(gb, hb); mt = {}; used = set()
        for i, q in enumerate(gid):
            if q in last and last[q] in hid:
                j = hid.index(last[q])
                if I[i, j] >= thr and j not in used: mt[i] = j; used.add(j)
        ri = [i for i in range(len(gid)) if i not in mt]; cj = [j for j in range(len(hid)) if j not in used]
        if ri and cj:
            sub = I[np.ix_(ri, cj)]; r, c = linear_sum_assignment(-sub)
            for x, y in zip(r, c):
                if sub[x, y] >= thr: mt[ri[x]] = cj[y]; used.add(cj[y])
        for i, j in mt.items():
            if gid[i] in last and last[gid[i]] != hid[j]: idsw += 1
            last[gid[i]] = hid[j]; ious.append(I[i, j])
        fn += len(gid) - len(mt); fp += len(hid) - len(mt)
    return dict(MOTA=100 * (1 - (fn + fp + idsw) / tot), IDSW=idsw, FN=fn, FP=fp, IoU=float(np.mean(ious)))

VARIANTS = {
    "A: ByteTrack (CV, xyah)":            dict(mode="xyah", order=1),
    "B: +CA, xywh (Zhang vd. 2024)":      dict(mode="xywh", order=2),
    "C: B + guvene duyarli R":            dict(mode="xywh", order=2, adaptive=True),
    "D: C + NWD iliskilendirme":          dict(mode="xywh", order=2, adaptive=True, nwd=True),
    "E: D + kamera telafisi (ONERILEN)":  dict(mode="xywh", order=2, adaptive=True, nwd=True, cmc=True),
}

if __name__ == "__main__":
    seeds = range(1000, 1060); res = {k: [] for k in VARIANTS}; tm = {k: 0.0 for k in VARIANTS}; nf = 0
    for s in seeds:
        gt, dets, egos = make_sequence(s); nf += len(gt)
        for k, cfg in VARIANTS.items():
            tr = Tracker(**cfg); out = []; t0 = time.perf_counter()
            for (b, sc), e in zip(dets, egos): out.append(tr.update(b, sc, e))
            tm[k] += time.perf_counter() - t0; res[k].append(evaluate(gt, out))
    summ = {}
    print(f"{'Yontem':38s} MOTA(%)        IDSW/dizi   FN/dizi   FP/dizi   IoU     FPS")
    for k in VARIANTS:
        r = res[k]; f = lambda m: (np.mean([x[m] for x in r]), np.std([x[m] for x in r]))
        summ[k] = {m: f(m) for m in ["MOTA", "IDSW", "FN", "FP", "IoU"]}; summ[k]["FPS"] = nf / tm[k]
        print(f"{k:38s} {f('MOTA')[0]:5.1f}±{f('MOTA')[1]:3.1f}   {f('IDSW')[0]:6.2f}    {f('FN')[0]:7.1f}   {f('FP')[0]:7.1f}   {f('IoU')[0]:.3f}  {nf/tm[k]:.0f}")
    json.dump(summ, open("results.json", "w"), indent=1)
