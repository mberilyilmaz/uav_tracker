"""Coklu-IHA deneyi (4. Anti-UAV yarismasi, Track-3 MultiUAV egitim videolari).
Kullanim:  python coklu_test.py [--klasor multi] [--bolum test]
multi/bolme.json: 'ayar' (dedektorun egitildigi 30 dizi) ve 'test' (hic kullanilmayan 30 dizi).
Her dizide ayni dedektor ciktisi ByteTrack'e ve onerilen takipciye verilir; MOTA merkez uzakligi (<= 8 px) ile hesaplanir."""
import argparse, json, os, time, numpy as np, cv2
from tracker import Tracker
from coklu import MultiDetector, gt_oku
from merkez_eval import evaluate_merkez
CFG = {"bytetrack": dict(mode="xyah", order=1, min_hits=3),
       "ours": dict(mode="xywh", order=2, adaptive=True, nwd=True, cmc=True, min_hits=3)}
BINA = {"MultiUAV-175", "MultiUAV-265", "MultiUAV-268", "MultiUAV-270", "MultiUAV-275", "MultiUAV-283", "MultiUAV-295", "MultiUAV-300"}
ap = argparse.ArgumentParser(); ap.add_argument("--klasor", default="multi"); ap.add_argument("--bolum", default="test"); a = ap.parse_args()
sq = json.load(open(os.path.join(a.klasor, "bolme.json")))[a.bolum]; det = MultiDetector(thr=0.5); R = {}
print(f"{'Dizi':14s} {'IHA/kare':>8s} {'ByteTrack MOTA/IDSW':>20s} {'Onerilen MOTA/IDSW':>20s}")
for s in sq:
    cap = cv2.VideoCapture(os.path.join(a.klasor, s + ".mp4")); gt = gt_oku(os.path.join(a.klasor, s + ".txt")); dets = []; t0 = time.time()
    while True:
        ok, f = cap.read()
        if not ok: break
        dets.append(det(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
    G = [gt.get(i + 1, []) for i in range(len(dets))]; R[s] = {}
    for k, c in CFG.items():
        t = Tracker(**c); R[s][k] = evaluate_merkez(G, [t.update(b, p, None) for b, p in dets])
    print(f"{s:14s} {np.mean([len(x) for x in G]):8.0f} {R[s]['bytetrack']['MOTA']:14.1f} /{R[s]['bytetrack']['IDSW']:4d} {R[s]['ours']['MOTA']:14.1f} /{R[s]['ours']['IDSW']:4d}   ({len(dets)/(time.time()-t0):.1f} FPS)", flush=True)
for ad, grup in (("TUMU", sq), ("gokyuzu/orman", [s for s in sq if s not in BINA]), ("bina onu", [s for s in sq if s in BINA])):
    if not grup: continue
    print(f"\n{ad} ({len(grup)} dizi)")
    for k in CFG:
        m = lambda q: np.mean([R[s][k][q] for s in grup])
        print(f"  {k:10s} MOTA {m('MOTA'):.1f}  IDSW {m('IDSW'):.1f}  FN {m('FN'):.0f}  FP {m('FP'):.0f}")
json.dump(R, open(f"coklu_sonuc_{a.bolum}.json", "w"), indent=1)
