"""Anti-UAV dizisini uav_track.py'nin okuyacagi etikete cevirir.

Kullanim:
  python anti_uav_prepare.py DIZI_KLASORU --mod infrared      (veya visible)
Cikti: DIZI_KLASORU/<mod>_gt.txt   (frame,id,x,y,w,h,1,1,1 - sadece drone gorunen kareler)

Sonra:
  python uav_track.py --video DIZI_KLASORU/infrared.mp4 --gt DIZI_KLASORU/infrared_gt.txt --out sonuc.mp4
"""
import argparse, json, os, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor")
    ap.add_argument("--mod", choices=["infrared", "visible"], default="infrared")
    a = ap.parse_args()
    jp = os.path.join(a.klasor, a.mod + ".json")
    if not os.path.exists(jp):
        sys.exit(f"Dosya bulunamadi: {jp}")
    d = json.load(open(jp, encoding="utf-8"))
    print("JSON anahtarlari:", list(d.keys()))
    ex = d.get("exist")
    # kutu anahtari: bilinen adlari dene
    key = next((k for k in ("gt_rect", "gt", "rect", "bbox", "boxes") if k in d), None)
    if ex is None or key is None:
        sys.exit("Beklenen anahtarlar ('exist' ve kutu listesi) bulunamadi. "
                 "Yukaridaki anahtar listesini bana yazin, dosyaya gore uyarlarim.")
    rects = d[key]
    if len(rects) != len(ex):
        print(f"UYARI: exist ({len(ex)}) ve {key} ({len(rects)}) uzunluklari farkli, kisa olana gore devam ediliyor")
    n = min(len(ex), len(rects)); lines = []
    for i in range(n):
        r = rects[i]
        if ex[i] and r and len(r) == 4 and r[2] > 0 and r[3] > 0:
            lines.append(f"{i+1},1,{r[0]},{r[1]},{r[2]},{r[3]},1,1,1")
    out = os.path.join(a.klasor, a.mod + "_gt.txt")
    open(out, "w").write("\n".join(lines))
    print(f"{n} kare, {len(lines)} karede drone var. Yazildi: {out}")
    if lines:
        print("Ilk kutu (x,y,w,h):", lines[0].split(",")[2:6], "(kutular [x,y,genislik,yukseklik] varsayildi, ilk karede kontrol edin)")


if __name__ == "__main__":
    main()
