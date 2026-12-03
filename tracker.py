"""Gelistirilmis UAV takip modulu: CA-Kalman + guvene duyarli olcum gurultusu
+ NWD tabanli iliskilendirme + kamera hareketi telafisi (ByteTrack iskeleti)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def cxcywh(b):
    b = np.asarray(b, float).reshape(-1, 4)
    return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                     b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)


def iou_matrix(a, b):
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None] - inter + 1e-9)


def nwd_matrix(a, b, C=20.0):
    """Normalized Gaussian Wasserstein Distance benzerligi (Wang vd., 2021)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    A, B = cxcywh(a), cxcywh(b)
    d2 = ((A[:, None, 0] - B[None, :, 0]) ** 2 + (A[:, None, 1] - B[None, :, 1]) ** 2
          + ((A[:, None, 2] - B[None, :, 2]) / 2) ** 2 + ((A[:, None, 3] - B[None, :, 3]) / 2) ** 2)
    return np.exp(-np.sqrt(d2) / C)


class KalmanBox:
    def __init__(self, box, mode="xywh", order=2, adaptive=False, acc_scale=1.0):
        self.mode, self.order, self.adaptive, self.acc_scale = mode, order, adaptive, acc_scale
        d = 4 * (order + 1)
        self.x = np.zeros(d); self.x[:4] = self._z(box)
        self.F = np.eye(d); self.F[0:4, 4:8] = np.eye(4)
        if order == 2:
            self.F[0:4, 8:12] = 0.5 * np.eye(4); self.F[4:8, 8:12] = np.eye(4)
        self.H = np.zeros((4, d)); self.H[:, :4] = np.eye(4)
        ps, vs, as_ = self._std()
        s = [2 * ps, 10 * vs] + ([10 * as_] if order == 2 else [])
        self.P = np.diag(np.concatenate(s) ** 2)

    def _z(self, b):
        cx, cy, w, h = cxcywh(b)[0]
        return np.array([cx, cy, w / max(h, 1e-3), h]) if self.mode == "xyah" else np.array([cx, cy, w, h])

    def _std(self):
        h = max(self.x[3], 5.0)
        if self.mode == "xyah":
            ps = np.array([h / 20, h / 20, 1e-2, h / 20]); vs = np.array([h / 160, h / 160, 1e-5, h / 160])
        else:
            ps = np.array([h / 20] * 4); vs = np.array([h / 160] * 4)
        return ps, vs, vs * self.acc_scale

    def box(self):
        cx, cy, a, h = self.x[:4]
        h = max(h, 1.0); w = max(a * h if self.mode == "xyah" else a, 1.0)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def shift(self, dx, dy):
        self.x[0] += dx; self.x[1] += dy

    def predict(self):
        ps, vs, as_ = self._std()
        q = [ps, vs] + ([as_] if self.order == 2 else [])
        Q = np.diag(np.concatenate(q) ** 2)
        self.x = self.F @ self.x; self.P = self.F @ self.P @ self.F.T + Q

    def update(self, box, conf=1.0):
        ps, _, _ = self._std()
        R = np.diag(ps ** 2)
        if self.adaptive:                      # NSA Kalman (StrongSORT) benzeri
            R = R * max(1.0 - conf, 0.1)
        S = self.H @ self.P @ self.H.T + R
        K = np.linalg.solve(S, self.H @ self.P).T
        self.x = self.x + K @ (self._z(box) - self.H @ self.x)
        self.P = (np.eye(len(self.x)) - K @ self.H) @ self.P


class Track:
    def __init__(self, tid, box, cfg):
        self.id, self.hits, self.tsu = tid, 1, 0
        self.kf = KalmanBox(box, cfg["mode"], cfg["order"], cfg["adaptive"])


class Tracker:
    def __init__(self, mode="xywh", order=2, adaptive=False, nwd=False, cmc=False,
                 high_th=0.5, low_th=0.1, new_th=0.6, buffer=30, nwd_c=20.0, alpha=0.5,
                 match1=0.2, match2=0.5, min_hits=2):
        self.cfg = dict(mode=mode, order=order, adaptive=adaptive)
        self.nwd, self.cmc, self.min_hits = nwd, cmc, min_hits
        self.high_th, self.low_th, self.new_th, self.buffer = high_th, low_th, new_th, buffer
        self.nwd_c, self.alpha, self.m1, self.m2 = nwd_c, alpha, match1, match2
        self.tracks, self.next_id = [], 1

    def _sim(self, a, b):
        S = iou_matrix(a, b)
        if self.nwd:
            S = self.alpha * S + (1 - self.alpha) * nwd_matrix(a, b, self.nwd_c)
        return S

    def _assoc(self, a, b, thr):
        if len(a) == 0 or len(b) == 0:
            return [], list(range(len(a))), list(range(len(b)))
        S = self._sim(a, b)
        r, c = linear_sum_assignment(-S)
        m = [(i, j) for i, j in zip(r, c) if S[i, j] >= thr]
        mi, mj = {i for i, _ in m}, {j for _, j in m}
        return m, [i for i in range(len(a)) if i not in mi], [j for j in range(len(b)) if j not in mj]

    def update(self, boxes, scores, ego=None):
        boxes = np.asarray(boxes, float).reshape(-1, 4); scores = np.asarray(scores, float)
        for t in self.tracks:
            if self.cmc and ego is not None:
                t.kf.shift(*ego)
            t.kf.predict(); t.tsu += 1
        hi = np.where(scores >= self.high_th)[0]
        lo = np.where((scores >= self.low_th) & (scores < self.high_th))[0]
        pred = np.array([t.kf.box() for t in self.tracks]).reshape(-1, 4)
        m1, ut, uh = self._assoc(pred, boxes[hi], self.m1)
        for ti, dj in m1:
            t = self.tracks[ti]; t.kf.update(boxes[hi[dj]], scores[hi[dj]]); t.tsu = 0; t.hits += 1
        rem = [ti for ti in ut if self.tracks[ti].tsu == 1]
        m2, _, _ = self._assoc(pred[rem], boxes[lo], self.m2)
        for ri, dj in m2:
            t = self.tracks[rem[ri]]; t.kf.update(boxes[lo[dj]], scores[lo[dj]]); t.tsu = 0; t.hits += 1
        for dj in uh:
            if scores[hi[dj]] >= self.new_th:
                self.tracks.append(Track(self.next_id, boxes[hi[dj]], self.cfg)); self.next_id += 1
        self.tracks = [t for t in self.tracks if t.tsu <= self.buffer]
        return [(t.id, t.kf.box()) for t in self.tracks if t.tsu == 0 and t.hits >= self.min_hits]
