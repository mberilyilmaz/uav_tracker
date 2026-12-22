"""Coklu-IHA (suru) dedektoru: 4. Anti-UAV yarismasi Track-3 (MultiUAV) videolari icin.
Hem parlak (white top-hat) hem karanlik (black top-hat) lekeler aday olur; ozellikler vektorel (integral goruntu) hesaplanir."""
import cv2, numpy as np
from scipy import ndimage

SE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
ESIK = (8, 14, 24)
PAD = 6
NF = 16

def _kutu_topla(I, x0, y0, x1, y1):
    return I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]

def adaylar(gray):
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    H, W = g.shape
    gf = g.astype(np.float64)
    I1 = cv2.integral(gf); I2 = cv2.integral(gf * gf)
    B, F = [], []
    for pol, op in ((1, cv2.MORPH_TOPHAT), (-1, cv2.MORPH_BLACKHAT)):
        th = cv2.morphologyEx(g, op, SE)
        for t in ESIK:
            m = (th > t).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            if n <= 1: continue
            st = st[1:]; idx = np.arange(1, n)
            x, y, w, h, a = st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 4]
            ok = (a >= 4) & (np.maximum(w, h) <= 60) & (w >= 2) & (h >= 2)
            if not ok.any(): continue
            idx, x, y, w, h, a = idx[ok], x[ok], y[ok], w[ok], h[ok], a[ok]
            pk = np.asarray(ndimage.maximum(th, lab, idx), float)
            inn = np.asarray(ndimage.mean(gf, lab, idx), float)
            X0, Y0 = np.clip(x - PAD, 0, W), np.clip(y - PAD, 0, H)
            X1, Y1 = np.clip(x + w + PAD, 0, W), np.clip(y + h + PAD, 0, H)
            S1o, S2o = _kutu_topla(I1, X0, Y0, X1, Y1), _kutu_topla(I2, X0, Y0, X1, Y1)
            S1i, S2i = _kutu_topla(I1, x, y, x + w, y + h), _kutu_topla(I2, x, y, x + w, y + h)
            na = np.maximum((X1 - X0) * (Y1 - Y0) - w * h, 1)
            rm = (S1o - S1i) / na; rs = np.sqrt(np.maximum((S2o - S2i) / na - rm ** 2, 0))
            yog = np.full(len(idx), len(idx), float)
            B.append(np.stack([x, y, x + w, y + h], 1).astype(float))
            F.append(np.stack([w, h, h / w, a, a / (w * h), pk, inn, rm, rs, pol * (inn - rm),
                               pol * (inn - rm) / (rs + 1), np.full(len(idx), pol), np.full(len(idx), t),
                               np.log1p(yog), y / H, (y + h / 2 - H / 2) / H], 1).astype(float))
    if not B: return np.zeros((0, 4)), np.zeros((0, NF))
    return np.vstack(B), np.vstack(F)

def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    ix = np.maximum(0, np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]))
    iy = np.maximum(0, np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]))
    i = ix * iy; aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (aa[:, None] + bb[None, :] - i + 1e-9)

def gt_oku(yol):
    a = np.loadtxt(yol, delimiter=",", ndmin=2); d = {}
    for r in a:
        d.setdefault(int(r[0]), []).append((int(r[1]), [r[2], r[3], r[2] + r[4], r[3] + r[5]]))
    return d


class MultiDetector:
    """Kucuk ve cok sayida IHA icin: adaylar() + egitilmis gradyan artirmali agac (multi_model.json, sadece numpy).
    Model yalnizca 'ayar' dizilerinde egitildi (bolme.json)."""
    def __init__(self, model_path=None, thr=0.5):
        import json, os
        p = model_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "multi_model.json")
        d = json.load(open(p)); self.init, self.lr, self.thr = d["init"], d["lr"], thr
        self.trees = [tuple(np.array(t[k]) for k in ("f", "th", "l", "r", "v")) for t in d["trees"]]
    def prob(self, X):
        raw = np.full(len(X), self.init); idx = np.arange(len(X))
        for f, th, l, r, v in self.trees:
            node = np.zeros(len(X), int)
            for _ in range(12):
                leaf = l[node] == -1
                go = np.where(X[idx, np.where(leaf, 0, f[node])] <= th[node], l[node], r[node])
                node = np.where(leaf, node, go)
            raw += self.lr * v[node]
        return 1 / (1 + np.exp(-raw))
    def __call__(self, gray, ego=None):
        B, F = adaylar(gray)
        if not len(B): return np.zeros((0, 4)), np.zeros(0)
        p = self.prob(F); k = p >= self.thr; B, p = B[k], p[k]
        if not len(B): return np.zeros((0, 4)), np.zeros(0)
        I = iou_mat(B, B); keep = []
        for j in np.argsort(-p):
            if all(I[j, q] < 0.3 for q in keep): keep.append(j)
        return B[keep], np.clip(p[keep], 0.1, 0.99)
