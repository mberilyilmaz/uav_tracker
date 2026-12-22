"""Resmi Anti-UAV egitim (train) ve dogrulama (val) bolumlerinden YOLO verisi uretir.
Bizim 14 test dizimizin geldigi 6 kayit oturumu egitimden TAMAMEN cikarilir (oturum bazli ayrim korunur).
Kullanim: python yolo_hazirla_resmi.py <Anti-UAV-RGBT.zip> [--cikti yolo_veri_resmi] [--adim 20]"""
import argparse, json, os, re, zipfile, tempfile, cv2, collections
TEST_OTURUM = ("20190925_124000", "20190925_134301", "20190926_095902", "20190926_102042", "20190926_111509", "20190926_134054")
ap = argparse.ArgumentParser(); ap.add_argument("zip"); ap.add_argument("--cikti", default="yolo_veri_resmi")
ap.add_argument("--adim", type=int, default=20); ap.add_argument("--val_adim", type=int, default=30); a = ap.parse_args()
z = zipfile.ZipFile(a.zip); ad = z.namelist()
diz = {}
for n in ad:
    m = re.search(r"(train|val|test)/([^/]+)/infrared\.(mp4|json)$", n)
    if m: diz.setdefault((m.group(1), m.group(2)), {})[m.group(3)] = n
say = collections.Counter(b for b, _ in diz); print("zip icindeki IR diziler:", dict(say), flush=True)
oturum = lambda s: s[:15]
sec = [(b, s) for (b, s) in sorted(diz) if b in ("train", "val") and oturum(s) not in TEST_OTURUM and "mp4" in diz[(b, s)] and "json" in diz[(b, s)]]
cik = [(b, s) for (b, s) in sorted(diz) if b in ("train", "val") and oturum(s) in TEST_OTURUM]
print("kullanilacak:", collections.Counter(b for b, _ in sec), "| test oturumu oldugu icin cikarilan:", len(cik), flush=True)
print("egitim oturumlari:", sorted({oturum(s) for b, s in sec if b == "train"}), flush=True)
sayac = collections.Counter(); tmp = os.path.join(tempfile.gettempdir(), "uav_tmp.mp4")
for b, s in sec:
    bolum = "train" if b == "train" else "val"; adim = a.adim if bolum == "train" else a.val_adim
    for alt in ("images", "labels"): os.makedirs(os.path.join(a.cikti, alt, bolum), exist_ok=True)
    js = json.loads(z.read(diz[(b, s)]["json"]).decode("utf-8", "ignore"))
    ex, gr = js.get("exist", []), js.get("gt_rect", [])
    open(tmp, "wb").write(z.read(diz[(b, s)]["mp4"]))
    cap = cv2.VideoCapture(tmp); W, H = int(cap.get(3)), int(cap.get(4)); i = -1
    while True:
        ok, f = cap.read()
        if not ok: break
        i += 1
        var = i < len(ex) and ex[i] and i < len(gr) and len(gr[i]) == 4 and gr[i][2] > 0 and gr[i][3] > 0
        if not ((var and i % adim == 0) or (not var and i % (adim * 5) == 0)): continue
        n = f"{s}_{i:04d}"
        cv2.imwrite(os.path.join(a.cikti, "images", bolum, n + ".jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(a.cikti, "labels", bolum, n + ".txt"), "w") as fh:
            if var:
                x, y, w, h = gr[i]; x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
                if x1 > x0 and y1 > y0:
                    fh.write(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
        sayac[bolum] += 1
    cap.release(); print(b, s, dict(sayac), flush=True)
kok = os.path.abspath(a.cikti).replace("\\", "/")
open(os.path.join(a.cikti, "data.yaml"), "w").write(f"path: {kok}\ntrain: images/train\nval: images/val\nnames:\n  0: drone\n")
print("Hazir:", dict(sayac), flush=True)
