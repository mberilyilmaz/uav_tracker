"""Web sayfasi (site/) icin 30 dizinin takip CSV'lerini YOLO dedektoruyle yeniden uretir ve olcutleri yazar.
Kullanim: python site_yolo.py [--weights drone_ir.pt]"""
import argparse, csv, json, os, time, numpy as np, cv2
from uav_track import YoloDetector, load_gt
from tracker import Tracker
from sim_eval import evaluate
CFG = {"bytetrack": dict(mode="xyah", order=1, min_hits=3),
       "ours": dict(mode="xywh", order=2, adaptive=True, nwd=True, cmc=True, min_hits=3)}
TEST = ("20190925_124000", "20190925_134301", "20190926_095902", "20190926_102042", "20190926_111509", "20190926_134054")
ap = argparse.ArgumentParser(); ap.add_argument("--weights", default="drone_ir.pt"); a = ap.parse_args()
M = json.load(open("site/manifest.json")); det = YoloDetector(a.weights); R = {}
for q in M["sequences"]:
    s = q["name"]; cap = cv2.VideoCapture(os.path.join("veri", s, "infrared.mp4")); D = []; t0 = time.time()
    while True:
        ok, f = cap.read()
        if not ok: break
        D.append(det(f, None))
    g = load_gt(os.path.join("veri", s, "infrared_gt.txt")); G = [g.get(i + 1, []) for i in range(len(D))]; R[s] = {}
    for k, c in CFG.items():
        t = Tracker(**c); res = []; rows = [["frame", "id", "x1", "y1", "x2", "y2"]]
        for i, (b, p) in enumerate(D):
            out = t.update(b, p, None); res.append(out)
            rows += [[i + 1, tid, *[round(float(v), 1) for v in bx]] for tid, bx in out]
        with open(os.path.join("site", s, k + ".csv"), "w", newline="") as fh: csv.writer(fh).writerows(rows)
        R[s][k] = {x: float(v) for x, v in evaluate(G, res).items()}
    print(s, "test" if s.startswith(TEST) else "ayar", " ".join(f"{k}: {R[s][k]['MOTA']:.1f}/{int(R[s][k]['IDSW'])}" for k in CFG), f"{len(D)/(time.time()-t0):.0f} FPS", flush=True)
json.dump(R, open("site_yolo_sonuc.json", "w"), indent=1)
for ad, sq in (("TUM 30", list(R)), ("TEST 14", [s for s in R if s.startswith(TEST)]), ("AYAR 16", [s for s in R if not s.startswith(TEST)])):
    print(ad, " | ".join(f"{k} MOTA {np.mean([R[s][k]['MOTA'] for s in sq]):.1f} IDSW {np.mean([R[s][k]['IDSW'] for s in sq]):.1f}" for k in CFG))
