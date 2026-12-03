"""Birden fazla Anti-UAV IR dizisinde ByteTrack ile onerilen takipciyi karsilastirir.

Kullanim:
  python batch_ir.py veri
'veri' klasorunun icindeki her dizi klasoru (icinde infrared.mp4 ve infrared.json olan) islenir.
"""
import ast, os, re, subprocess, sys
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "veri"
seqs = sorted(d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, "infrared.mp4")))
if not seqs:
    sys.exit(f"'{root}' icinde infrared.mp4 iceren dizi klasoru bulunamadi.")
res = {"ours": [], "bytetrack": []}
print(f"{'Dizi':28s} {'Yontem':10s} MOTA   IDSW  FN    FP    IoU")
for s in seqs:
    d = os.path.join(root, s)
    subprocess.run([sys.executable, "anti_uav_prepare.py", d, "--mod", "infrared"], capture_output=True)
    for t in ("bytetrack", "ours"):
        out = subprocess.run([sys.executable, "uav_track.py", "--video", os.path.join(d, "infrared.mp4"),
                              "--gt", os.path.join(d, "infrared_gt.txt"), "--detector", "bright", "--tracker", t,
                              "--out", os.path.join(d, f"sonuc_{t}.mp4")], capture_output=True, text=True)
        m = re.search(r"GT degerlendirme: (\{.*\})", out.stdout)
        if not m:
            print(f"{s:28s} {t:10s} HATA: {(out.stderr or out.stdout)[-200:]}")
            continue
        r = ast.literal_eval(m.group(1)); res[t].append(r)
        print(f"{s:28s} {t:10s} {r['MOTA']:6.1f} {r['IDSW']:4d} {r['FN']:5d} {r['FP']:5d} {r['IoU']:.3f}")
print("\nORTALAMA (%d dizi)" % len(seqs))
for t in ("bytetrack", "ours"):
    if res[t]:
        f = lambda k: np.mean([x[k] for x in res[t]])
        print(f"{t:10s} MOTA={f('MOTA'):.1f} IDSW={f('IDSW'):.1f} FN={f('FN'):.0f} FP={f('FP'):.0f} IoU={f('IoU'):.3f}")
