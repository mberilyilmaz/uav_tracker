"""Hocaya gosterim: bir Anti-UAV dizisinde ByteTrack ile onerilen takipciyi yan yana oynatir.
Kullanim:  python demo.py veri\\20190925_111757_1_3
Gerekenler: dizi klasorunde infrared.mp4 ve infrared.json (yoksa/etiket yoksa kendisi hazirlar).
Cikti: dizi klasorune demo_yan_yana.mp4 yazar ve pencerede oynatir (q = cikis, bosluk = durdur).
"""
import os, subprocess, sys, cv2, numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else sys.exit("Kullanim: python demo.py DIZI_KLASORU")
vid, gtp = os.path.join(d, "infrared.mp4"), os.path.join(d, "infrared_gt.txt")
if not os.path.exists(gtp):
    subprocess.run([sys.executable, "anti_uav_prepare.py", d, "--mod", "infrared"], check=True)
outs = {}
for t in ("bytetrack", "ours"):
    outs[t] = os.path.join(d, f"sonuc_{t}.mp4")
    if not os.path.exists(outs[t]):
        print(f"{t} calistiriliyor (bir kac dakika surebilir)...")
        r = subprocess.run([sys.executable, "uav_track.py", "--video", vid, "--gt", gtp, "--detector", "bright",
                            "--tracker", t, "--out", outs[t]], capture_output=True, text=True)
        print([l for l in r.stdout.splitlines() if "GT deg" in l])
gt = {}
for l in open(gtp):
    a = l.split(","); gt[int(a[0])] = tuple(int(float(v)) for v in a[2:6])
caps = [cv2.VideoCapture(outs["bytetrack"]), cv2.VideoCapture(outs["ours"])]
names = ["ByteTrack (referans)", "Onerilen takipci"]
out = os.path.join(d, "demo_yan_yana.mp4"); wr = None; i = 0; pause = False; show = (os.name == "nt" or bool(os.environ.get("DISPLAY"))) and "--nogui" not in sys.argv
while True:
    fr = []
    for c in caps:
        ok, f = c.read()
        if not ok: break
        fr.append(f)
    if len(fr) < 2: break
    i += 1
    for k, f in enumerate(fr):
        if i in gt:
            x, y, w, h = gt[i]; cv2.rectangle(f, (x, y), (x + w, y + h), (0, 255, 0), 1)
        cv2.rectangle(f, (0, 0), (f.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(f, f"{names[k]}  kare {i}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(fr[1], "yesil ince kutu = gercek konum (etiket)", (8, fr[1].shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    both = np.hstack(fr)
    if wr is None:
        wr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (both.shape[1], both.shape[0]))
    wr.write(both)
    if show:
        try:
            cv2.imshow("demo", cv2.resize(both, None, fx=0.8, fy=0.8))
            k = cv2.waitKey(1 if not pause else 0) & 0xFF
            if k == ord("q"): break
            if k == 32: pause = not pause
        except cv2.error:
            show = False; print("Pencere acilamadi; yalnizca dosya yaziliyor.")
if wr: wr.release()
print("Yazildi:", out)
