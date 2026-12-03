"""Tespitleri bir kez hesapla, takipci varyantlarini karsilastir. Ayar: seed 7; rapor: seed 11,12,13 (gorulmemis)."""
import cv2, numpy as np, time, json, sys
from uav_track import EgoEstimator, MotionDetector, load_gt
from tracker import Tracker
from sim_eval import evaluate
import make_demo_video as mk
def detections(video):
    cap = cv2.VideoCapture(video); W, H = int(cap.get(3)), int(cap.get(4)); eg = EgoEstimator((H, W)); det = MotionDetector(); out = []; t = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        t0 = time.perf_counter(); g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); e = eg(g); b, s = det(g, e); t += time.perf_counter() - t0; out.append((b, s, e))
    return out, t / len(out)
def run(dets, cfg, gt):
    tr = Tracker(**cfg); res = []; t0 = time.perf_counter()
    for b, s, e in dets: res.append(tr.update(b, s, e))
    return evaluate(gt, res), (time.perf_counter() - t0) / len(dets)
V = {"A: ByteTrack": dict(mode="xyah", order=1), "B: Zhang vd. (ivmeli)": dict(mode="xywh", order=2),
     "E: Onerilen": dict(mode="xywh", order=2, adaptive=True, nwd=True, cmc=True)}
if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else [7]; mode = sys.argv[1] if len(sys.argv) > 1 else "tune"
    cache = {}
    for sd in seeds:
        mk.main(f"v{sd}.mp4", f"v{sd}_gt.txt", seed=sd); g = load_gt(f"v{sd}_gt.txt"); cache[sd] = (detections(f"v{sd}.mp4"), [g[i + 1] for i in range(300)])
    if mode == "tune":
        for mh in (2, 3, 4, 5):
            for n, c in V.items():
                r, _ = run(cache[seeds[0]][0][0], dict(c, min_hits=mh), cache[seeds[0]][1]); print(f"min_hits={mh} {n:24s} MOTA={r['MOTA']:.1f} IDSW={r['IDSW']} FN={r['FN']} FP={r['FP']}")
    else:
        mh = int(sys.argv[2]); seeds = [int(x) for x in sys.argv[3:]]; tot = {n: [] for n in V}
        for sd in seeds:
            for n, c in V.items():
                r, tt = run(cache[sd][0][0], dict(c, min_hits=mh), cache[sd][1]); r["trk_ms"] = tt * 1000; r["det_ms"] = cache[sd][0][1] * 1000; tot[n].append(r)
        for n in V:
            m = lambda k: np.mean([x[k] for x in tot[n]]); s = lambda k: np.std([x[k] for x in tot[n]])
            print(f"{n:24s} MOTA={m('MOTA'):.1f}±{s('MOTA'):.1f} IDSW={m('IDSW'):.1f} FN={m('FN'):.0f} FP={m('FP'):.0f} IoU={m('IoU'):.3f}")
        print("sure(ms/kare): tespit+ego=%.1f  takipci=%.2f" % (np.mean([x['det_ms'] for x in tot['E: Onerilen']]), np.mean([x['trk_ms'] for x in tot['E: Onerilen']])))
