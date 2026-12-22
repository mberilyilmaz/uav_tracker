"""IHA tespit + takip uygulamasi.
  python uav_track.py --video in.mp4 --detector motion --out out.mp4 [--gt gt.txt] [--tracker ours|bytetrack]
  python uav_track.py --video in.mp4 --detector yolo --weights drone.pt --out out.mp4
  python uav_track.py --video multi/MultiUAV-150.mp4 --gt multi/MultiUAV-150.txt --detector multi --show   (coklu IHA)
Cikti: annotated video, <out>.csv (frame,id,x1,y1,x2,y2), GT verilirse MOTA/IDSW."""
import argparse, collections, csv, time, numpy as np, cv2
from tracker import Tracker

class EgoEstimator:
    """Kamera kaymasi: yuksek-gecirenli faz korelasyonu + kaba-ince (piramit) tarama; en kucuk artik farki secilir."""
    def __init__(self, shape):
        h, w = shape; self.win = cv2.createHanningWindow((w // 2, h // 2), cv2.CV_32F); self.last = np.zeros(2); self.prev = None
    @staticmethod
    def _resid(a, b, s, sc):
        M = np.float32([[1, 0, s[0] * sc], [0, 1, s[1] * sc]]); h, w = a.shape; m = 8
        return float(np.mean(np.minimum(cv2.absdiff(b, cv2.warpAffine(a, M, (w, h), borderMode=cv2.BORDER_REPLICATE))[m:-m, m:-m], 30)))
    def __call__(self, gray):
        g = np.float32(cv2.GaussianBlur(gray, (5, 5), 0)); hp = None
        g2 = cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); g4 = cv2.resize(g2, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        hp = g2 - cv2.GaussianBlur(g2, (0, 0), 3)
        if self.prev is None:
            self.prev = (g2, g4, hp); return None
        p2, p4, php = self.prev; self.prev = (g2, g4, hp)
        ph = 2 * np.array(cv2.phaseCorrelate(php, hp, self.win)[0])
        # 1) kaba: 1/4 cozunurlukte +-16 px tam tarama
        c1 = min(((self._resid(p4, g4, (dx, dy), 1), dx, dy) for dx in range(-4, 5) for dy in range(-4, 5)))
        coarse = np.array([c1[1] * 4.0, c1[2] * 4.0])
        # 2) ince: 1/2 cozunurlukte aday havuzu
        cands = [ph, np.round(ph), np.zeros(2), self.last] + [coarse + [i, j] for i in range(-3, 4) for j in range(-3, 4)]
        s = min(cands, key=lambda c: self._resid(p2, g2, c, .5) + 0.01 * np.linalg.norm(c - self.last))
        self.last = s; return s

class MotionDetector:
    """Kamera hareketi telafili medyan-arka-plan dedektoru (egitim gerektirmez).
    Son kareler mevcut kareye hizalanir, piksel medyani arka plani verir; hedef medyanda kaybolur."""
    def __init__(self, thr=24, min_area=20, max_area=2500, lags=(3, 6, 9, 12, 15)):
        self.thr, self.mn, self.mx, self.lags = thr, min_area, max_area, lags
        self.hist = collections.deque(maxlen=max(lags)); self.cum = np.zeros(2)
    def __call__(self, gray, ego):
        self.cum = self.cum + (ego if ego is not None else 0)
        g = cv2.GaussianBlur(gray, (5, 5), 0); h, w = g.shape; stack = []
        for lag in self.lags:
            if len(self.hist) >= lag:
                pg, pc = self.hist[-lag]; s = self.cum - pc
                stack.append(cv2.warpAffine(pg, np.float32([[1, 0, s[0]], [0, 1, s[1]]]), (w, h), borderMode=cv2.BORDER_REPLICATE))
        self.hist.append((g, self.cum.copy()))
        if len(stack) < 3: return np.zeros((0, 4)), np.zeros(0)
        d = cv2.absdiff(g, np.median(np.stack(stack), 0).astype(np.uint8))
        d[:30], d[-30:], d[:, :30], d[:, -30:] = 0, 0, 0, 0
        m = (d > self.thr).astype(np.uint8)
        m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2)
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        boxes, scores = [], []
        for i in range(1, n):
            x, y, bw, bh, ar = st[i]
            if self.mn <= ar <= self.mx and max(bw, bh) <= 60:
                boxes.append([x + 2, y + 2, x + bw - 2, y + bh - 2])
                scores.append(float(np.clip(d[y:y + bh, x:x + bw].mean() / 30.0, 0.1, 0.99)))
        return np.array(boxes, float).reshape(-1, 4), np.array(scores)

class BrightDetector:
    """Kizilotesi (IR) icin parlak-leke dedektoru: white top-hat + coklu esik + 'izolasyon' suzgeci.
    Dron gokyuzunde parlak bir leke, cevresi (halka) karanlik; bina kenari/bulut adaylarinin cevresi parlak.
    Bu nedenle halkanin parlak piksel orani (rbright) dusuk olmayan adaylar elenir. Ust bant (yazilar) yok sayilir.
    Esikler 3 ayri dizide (tune/) ayarlandi, diger dizilerde bagimsiz sinandi."""
    def __init__(self, k=61, thrs=(20, 50), min_area=300, min_w=25, max_size=130, top=95,
                 rb_max=0.15, rmax_max=160, peak_min=60):
        self.thrs, self.mn, self.mw, self.mx, self.top = thrs, min_area, min_w, max_size, top
        self.rb, self.rm, self.pk = rb_max, rmax_max, peak_min
        self.se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        self.k1, self.k2 = np.ones((21, 21), np.uint8), np.ones((5, 5), np.uint8)

    def __call__(self, gray, ego=None):
        g = cv2.GaussianBlur(gray, (5, 5), 0)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, self.se); th[:self.top] = 0
        B, S = [], []
        for t in self.thrs:
            m = cv2.morphologyEx((th > t).astype(np.uint8), cv2.MORPH_CLOSE, self.k2)
            n, lab, st, _ = cv2.connectedComponentsWithStats(m)
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if a < self.mn or w < self.mw or max(w, h) > self.mx:
                    continue
                pk = th[y:y + h, x:x + w].max()
                if pk < self.pk:
                    continue
                x0, y0 = max(0, x - 12), max(0, y - 12); x1, y1 = x + w + 12, y + h + 12
                sub = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
                ring = cv2.dilate(sub, self.k1) - cv2.dilate(sub, self.k2)
                gs = g[y0:y1, x0:x1]; rv = gs[ring > 0]
                if rv.size == 0:
                    continue
                inn = gs[sub > 0].mean()
                if (rv > inn * 0.8).mean() > self.rb or np.percentile(rv, 90) > self.rm:
                    continue
                B.append([x, y, x + w, y + h]); S.append(float(np.clip(pk / 120.0, 0.1, 0.99)))
        if not B:
            return np.zeros((0, 4)), np.zeros(0)
        B, S = np.array(B, float), np.array(S)
        keep = []                       # ayni nesne icin farkli esiklerden gelen kutulari birlestir (NMS)
        for i in np.argsort(-S):
            if all(_iou1(B[i], B[j]) < 0.3 for j in keep):
                keep.append(i)
        return B[keep], S[keep]


def _iou1(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


class LearnedDetector:
    """Ogrenilmis aday dogrulayici (kizilotesi). Adaylar parlak-leke (white top-hat) ile cok esikte uretilir;
    her aday icin 13 ozellik (boyut, en-boy, tepe kontrast, halka parlakligi vb.) hesaplanir ve
    egitilmis bir gradyan artirmali agac modeli (learned_model.json) 'dron olma olasiligi' verir.
    Model sadece 'ayar' oturumlarinda egitildi; hic gorulmemis oturumlarda sinandi. Ek kutuphane gerekmez (sadece numpy)."""
    def __init__(self, model_path=None, thr=0.5, thrs=(20, 35, 50), top=95):
        import json, os
        p = model_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "learned_model.json")
        d = json.load(open(p)); self.init, self.lr, self.thr, self.thrs, self.top = d["init"], d["lr"], thr, thrs, top
        self.trees = [tuple(np.array(t[k]) for k in ("f", "th", "l", "r", "v")) for t in d["trees"]]
        self.se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
        self.k1, self.k2, self.kc = np.ones((21, 21), np.uint8), np.ones((5, 5), np.uint8), np.ones((5, 5), np.uint8)
    def _prob(self, X):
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
        g = cv2.GaussianBlur(gray, (5, 5), 0)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, self.se); th[:self.top] = 0
        B, F = [], []
        for t in self.thrs:
            m = cv2.morphologyEx((th > t).astype(np.uint8), cv2.MORPH_CLOSE, self.kc)
            n, lab, st, _ = cv2.connectedComponentsWithStats(m)
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if a < 60 or w < 8 or max(w, h) > 130: continue
                pk = float(th[y:y + h, x:x + w].max())
                if pk < 40: continue
                x0, y0 = max(0, x - 12), max(0, y - 12); x1, y1 = x + w + 12, y + h + 12
                sub = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
                ring = cv2.dilate(sub, self.k1) - cv2.dilate(sub, self.k2)
                gs = g[y0:y1, x0:x1]; rv = gs[ring > 0]
                if rv.size == 0: continue
                inn = float(gs[sub > 0].mean()); rm = float(rv.mean())
                B.append([x, y, x + w, y + h])
                F.append([w, h, h / (w + 1e-9), a, a / (w * h + 1e-9), pk, float((rv > inn * 0.8).mean()),
                          float(np.percentile(rv, 90)), inn, rm, float(rv.std()), inn - rm, t])
        if not B: return np.zeros((0, 4)), np.zeros(0)
        p = self._prob(np.array(F, float)); m = p >= self.thr
        if not m.any(): return np.zeros((0, 4)), np.zeros(0)
        B, S = np.array(B, float)[m], np.clip(p[m], 0.1, 0.99); keep = []
        for i in np.argsort(-S):
            if all(_iou1(B[i], B[j]) < 0.3 for j in keep): keep.append(i)
        return B[keep], S[keep]


class YoloDetector:
    def __init__(self, weights, conf=0.1):
        from ultralytics import YOLO
        self.m, self.conf = YOLO(weights), conf
    def __call__(self, frame_bgr, ego):
        r = self.m(frame_bgr, conf=self.conf, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

class HybridDetector:
    """Birlesik dedektor: YOLO (egitilmis agirlik) ve LearnedDetector kutulari birlestirilir, ust uste binenlerden
    skoru yuksek olan kalir. Iki dedektor birbirini tamamlar: YOLO bazi zor sahnelerde, learned bazi sahnelerde daha iyidir."""
    def __init__(self, weights, conf=0.1):
        self.y, self.l = YoloDetector(weights, conf), LearnedDetector()
    def __call__(self, frame_bgr, ego=None):
        b1, s1 = self.y(frame_bgr, ego); b2, s2 = self.l(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), ego)
        b = np.vstack([np.asarray(b1, float).reshape(-1, 4), np.asarray(b2, float).reshape(-1, 4)]); s = np.concatenate([s1, s2]); keep = []
        for i in np.argsort(-s):
            if all(_iou1(b[i], b[j]) < 0.5 for j in keep): keep.append(i)
        return b[keep], s[keep]

def load_gt(path):
    d = collections.defaultdict(list)
    for l in open(path):
        f, i, x, y, w, h = l.split(",")[:6]; d[int(f)].append((int(i), np.array([float(x), float(y), float(x) + float(w), float(y) + float(h)])))
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True); ap.add_argument("--out", default="out.mp4")
    ap.add_argument("--detector", choices=["motion", "bright", "learned", "multi", "yolo", "hybrid"], default="motion"); ap.add_argument("--weights")
    ap.add_argument("--tracker", choices=["ours", "bytetrack"], default="ours"); ap.add_argument("--gt"); ap.add_argument("--show", action="store_true", help="canli pencere ac (q: cikis, bosluk: durdur)")
    a = ap.parse_args()
    cfg = dict(mode="xywh", order=2, adaptive=True, nwd=True, cmc=True, min_hits=3) if a.tracker == "ours" else dict(mode="xyah", order=1, min_hits=3)
    trk = Tracker(**cfg); det = {"motion": MotionDetector, "bright": BrightDetector, "learned": LearnedDetector, "multi": lambda: __import__("coklu").MultiDetector()}.get(a.detector, lambda: HybridDetector(a.weights) if a.detector == "hybrid" else YoloDetector(a.weights))()
    cap = cv2.VideoCapture(a.video); W, H = int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(5) or 30, (W, H))
    ego_est = EgoEstimator((H, W)); trails = collections.defaultdict(lambda: collections.deque(maxlen=50))
    rows = []; res = []; fi = 0; t0 = time.perf_counter()
    gts = load_gt(a.gt) if (a.gt and a.show) else {}
    while True:
        ok, f = cap.read()
        if not ok: break
        fi += 1; gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        ego = ego_est(gray) if a.detector == "motion" else None
        b, s = det(f, ego) if a.detector in ("yolo", "hybrid") else det(gray, ego)
        out = trk.update(b, s, ego); res.append(out)
        for tid, bx in out:
            x1, y1, x2, y2 = map(int, bx); rows.append([fi, tid, *np.round(bx, 1)])
            trails[tid].append(((x1 + x2) // 2, (y1 + y2) // 2))
            ince = a.detector == "multi"
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 0, 255), 1 if ince else 2); cv2.putText(f, str(tid) if ince else f"UAV {tid}", (x1, max(12, y1 - 3)), 0, 0.35 if ince else 0.5, (0, 0, 255), 1)
            pts = np.array(trails[tid], np.int32).reshape(-1, 1, 2); cv2.polylines(f, [pts], False, (0, 255, 255), 1)
        vw.write(f)
        if a.show:
            for _, g in gts.get(fi, []):
                cv2.rectangle(f, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 255, 0), 1)
            cv2.putText(f, f"{a.tracker} | kare {fi} | {fi/(time.perf_counter()-t0):.1f} FPS | q: cikis", (8, H - 10), 0, 0.5, (0, 255, 0), 1)
            cv2.imshow("IHA takip", f); k = cv2.waitKey(1) & 0xFF
            if k == ord("q"): break
            if k == 32: cv2.waitKey(0)
    dt = time.perf_counter() - t0; vw.release()
    csv.writer(open(a.out + ".csv", "w")).writerows([["frame", "id", "x1", "y1", "x2", "y2"]] + rows)
    print(f"{fi} kare, {fi/dt:.1f} FPS (tespit+takip, CPU), benzersiz iz sayisi: {len({r[1] for r in rows})}")
    if a.gt:
        from sim_eval import evaluate
        g = load_gt(a.gt); gt = [g.get(i + 1, []) for i in range(fi)]
        print("GT degerlendirme:", {k: round(v, 3) for k, v in evaluate(gt, res).items()})
        if a.detector == "multi":
            from merkez_eval import evaluate_merkez
            print("GT degerlendirme (merkez uzakligi <= 8 px, kucuk hedefler):", {k: round(v, 3) for k, v in evaluate_merkez(gt, res).items()})
if __name__ == "__main__": main()
