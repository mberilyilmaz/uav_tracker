"""YOLO egitim verisi uretir: veri/ altindaki Anti-UAV IR dizilerinden goruntu + etiket.
Kullanim:  python yolo_hazirla.py veri [--cikti yolo_veri] [--adim 4]
Dizi esleme (kayit oturumuna gore, test dizileri HIC kullanilmaz):
  egitim: 111757, 124612, 200805 oturumlari   dogrulama: 193610 oturumu   test: digerleri (burada uretilmez)"""
import argparse, os, subprocess, sys
import cv2

EGITIM = ("20190925_111757", "20190925_124612", "20190925_200805")
DOGRULAMA = ("20190925_193610",)

def gt_oku(yol):
    d = {}
    for l in open(yol):
        a = l.strip().split(",")
        if len(a) < 6: continue
        x, y, w, h = map(float, a[2:6])
        if w > 0 and h > 0: d[int(a[0])] = (x, y, w, h)
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("veri"); ap.add_argument("--cikti", default="yolo_veri"); ap.add_argument("--adim", type=int, default=4)
    a = ap.parse_args()
    sayac = {"train": 0, "val": 0}
    for s in sorted(os.listdir(a.veri)):
        d = os.path.join(a.veri, s); vid = os.path.join(d, "infrared.mp4")
        if not os.path.exists(vid): continue
        bolum = "train" if s.startswith(EGITIM) else "val" if s.startswith(DOGRULAMA) else None
        if bolum is None: continue
        isaret = os.path.join(a.cikti, f".bitti_{s}")
        if os.path.exists(isaret): continue          # yarim kalirsa kaldigi yerden devam eder
        gtp = os.path.join(d, "infrared_gt.txt")
        if not os.path.exists(gtp):
            subprocess.run([sys.executable, "anti_uav_prepare.py", d, "--mod", "infrared"], check=True)
        gt = gt_oku(gtp)
        for alt in ("images", "labels"): os.makedirs(os.path.join(a.cikti, alt, bolum), exist_ok=True)
        cap = cv2.VideoCapture(vid); W, H = int(cap.get(3)), int(cap.get(4)); i = 0
        while True:
            ok, f = cap.read()
            if not ok: break
            i += 1
            var = i in gt
            if not ((var and i % a.adim == 0) or (not var and i % 20 == 0)): continue   # hedefsiz kareler seyrek (negatif ornek)
            ad = f"{s}_{i:04d}"
            cv2.imwrite(os.path.join(a.cikti, "images", bolum, ad + ".jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(os.path.join(a.cikti, "labels", bolum, ad + ".txt"), "w") as fh:
                if var:
                    x, y, w, h = gt[i]
                    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
                    fh.write(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
            sayac[bolum] += 1
        open(isaret, "w").close(); print(s, bolum, flush=True)
    kok = os.path.abspath(a.cikti).replace("\\", "/")
    open(os.path.join(a.cikti, "data.yaml"), "w").write(f"path: {kok}\ntrain: images/train\nval: images/val\nnames:\n  0: drone\n")
    sayac = {b: len(os.listdir(os.path.join(a.cikti, "images", b))) for b in ("train", "val")}
    print("Hazir:", sayac, "->", os.path.join(a.cikti, "data.yaml"))

if __name__ == "__main__":
    main()
