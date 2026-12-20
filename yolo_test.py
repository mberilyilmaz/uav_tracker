"""Test dizilerinde YOLO ve ogrenilmis (learned) dedektoru ayni takipcilerle karsilastirir.
Kullanim:  python yolo_test.py veri [--weights drone_ir.pt] [--conf 0.1]
Dedektor ciktilari bir kez hesaplanir, ByteTrack ve onerilen takipci ayni ciktiyi kullanir."""
import argparse, json, os, pickle, numpy as np, cv2
from tracker import Tracker
from sim_eval import evaluate
from uav_track import LearnedDetector, load_gt

TEST = ("20190925_124000", "20190925_134301", "20190926_095902", "20190926_102042", "20190926_111509", "20190926_134054")
CFG = {"bytetrack": dict(mode="xyah", order=1, min_hits=3),
       "ours": dict(mode="xywh", order=2, adaptive=True, nwd=True, cmc=True, min_hits=3)}

def yolo_tespit(model, yol, conf):
    cap = cv2.VideoCapture(yol); kareler = []
    while True:
        ok, f = cap.read()
        if not ok: break
        kareler.append(f)
    out = []
    for i in range(0, len(kareler), 32):
        for r in model.predict(kareler[i:i + 32], imgsz=640, conf=conf, verbose=False):
            out.append((r.boxes.xyxy.cpu().numpy().reshape(-1, 4), r.boxes.conf.cpu().numpy()))
    return out, kareler

def learned_tespit(kareler):
    det = LearnedDetector()
    return [det(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in kareler]

def birlestir(d1, d2, iou_esik=0.5):
    """Iki dedektorun kutularini birlestirir; ust uste binenlerden skoru yuksek olan kalir (NMS)."""
    out = []
    for (b1, s1), (b2, s2) in zip(d1, d2):
        b = np.vstack([b1, b2]).reshape(-1, 4); s = np.concatenate([s1, s2]); keep = []
        for i in np.argsort(-s):
            if all(_iou(b[i], b[j]) < iou_esik for j in keep): keep.append(i)
        out.append((b[keep], s[keep]))
    return out

def _iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)

def degerlendir(dets, gt, n):
    sonuc = {}
    for ad, cfg in CFG.items():
        t = Tracker(**cfg); res = [t.update(b, s, None) for b, s in dets]
        sonuc[ad] = evaluate([gt.get(i + 1, []) for i in range(n)], res)
    return sonuc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("veri"); ap.add_argument("--weights", default="drone_ir.pt"); ap.add_argument("--conf", type=float, default=0.1)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights); tum = {}; sonuc_dizi = {}
    print(f"{'Dizi':22s} {'Dedektor':9s} {'ByteTrack MOTA/IDSW':>20s} {'Onerilen MOTA/IDSW':>20s}")
    for s in sorted(os.listdir(a.veri)):
        if not s.startswith(TEST): continue
        d = os.path.join(a.veri, s); gtp = os.path.join(d, "infrared_gt.txt")
        if not os.path.exists(gtp): continue
        gt = load_gt(gtp); onbellek = os.path.join("tespit_onbellek", s + ".pkl")
        if os.path.exists(onbellek):
            yd, ld, n = pickle.load(open(onbellek, "rb"))
        else:
            yd, kareler = yolo_tespit(model, os.path.join(d, "infrared.mp4"), a.conf); ld = learned_tespit(kareler); n = len(kareler)
            os.makedirs("tespit_onbellek", exist_ok=True); pickle.dump((yd, ld, n), open(onbellek, "wb"))
        for ad, dets in (("yolo", yd), ("learned", ld), ("birlesik", birlestir(yd, ld))):
            r = degerlendir(dets, gt, n); tum.setdefault(ad, []).append(r); sonuc_dizi.setdefault(s, {})[ad] = r
            print(f"{s[-12:]:22s} {ad:9s} {r['bytetrack']['MOTA']:14.1f} /{r['bytetrack']['IDSW']:4d} {r['ours']['MOTA']:14.1f} /{r['ours']['IDSW']:4d}", flush=True)
    print("\nORTALAMA (test dizileri):")
    for ad, rs in tum.items():
        m = lambda t, k: np.mean([x[t][k] for x in rs])
        print(f"{ad:9s} ByteTrack MOTA {m('bytetrack','MOTA'):.1f} IDSW {m('bytetrack','IDSW'):.1f} FP {m('bytetrack','FP'):.0f} | Onerilen MOTA {m('ours','MOTA'):.1f} IDSW {m('ours','IDSW'):.1f} FP {m('ours','FP'):.0f}  ({len(rs)} dizi)")
    json.dump(sonuc_dizi, open("yolo_test_sonuc.json", "w"))

if __name__ == "__main__":
    main()
