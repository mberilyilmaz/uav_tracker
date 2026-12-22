"""Kucuk hedefler icin MOTA: eslestirme IoU yerine merkez uzakligi ile (d <= ESIK piksel).
Ayni CLEAR-MOT kurallari (sim_eval.evaluate ile ayni mantik), sadece benzerlik olcusu farkli."""
import numpy as np
from scipy.optimize import linear_sum_assignment
ESIK = 8.0
def _sim(a, b):
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    ca = (a[:, :2] + a[:, 2:]) / 2; cb = (b[:, :2] + b[:, 2:]) / 2
    d = np.linalg.norm(ca[:, None] - cb[None], axis=2)
    return np.where(d <= ESIK, 1 - d / (ESIK + 1e-9) + 1e-6, 0.0)
def evaluate_merkez(gt, out):
    last = {}; fn = fp = idsw = tot = 0
    for g, h in zip(gt, out):
        gid = [x[0] for x in g]; gb = np.array([x[1] for x in g], float).reshape(-1, 4)
        hid = [x[0] for x in h]; hb = np.array([x[1] for x in h], float).reshape(-1, 4)
        tot += len(gid); S = _sim(gb, hb); mt = {}; used = set()
        for i, q in enumerate(gid):
            if q in last and last[q] in hid:
                j = hid.index(last[q])
                if S[i, j] > 0 and j not in used: mt[i] = j; used.add(j)
        ri = [i for i in range(len(gid)) if i not in mt]; cj = [j for j in range(len(hid)) if j not in used]
        if ri and cj:
            sub = S[np.ix_(ri, cj)]; r, c = linear_sum_assignment(-sub)
            for x, y in zip(r, c):
                if sub[x, y] > 0: mt[ri[x]] = cj[y]; used.add(cj[y])
        for i, j in mt.items():
            if gid[i] in last and last[gid[i]] != hid[j]: idsw += 1
            last[gid[i]] = hid[j]
        fn += len(gid) - len(mt); fp += len(hid) - len(mt)
    return dict(MOTA=100 * (1 - (fn + fp + idsw) / tot), IDSW=idsw, FN=fn, FP=fp, GT=tot)
