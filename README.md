# IHA Takibi: Kamera Hareketi Telafili, NWD Tabanlı Geliştirilmiş ByteTrack

Zhang vd., "UAV Hunter" (Drones, 2024) makalesinin tespit ve takip kısmını temel alan uygulama (ag yakalama kapsam dışı).
Takipçi: ivmeli Kalman, güvene duyarlı ölçüm gürültüsü, NWD tabanlı ilişkilendirme, kamera hareketi telafisi.

## Kurulum
    pip install -r requirements.txt

## Anti-UAV verisi (bu depoda yok, ayrı indirilir)
Anti-UAV300 veri kümesini indirin ve dizi klasörlerini `veri/` altına koyun
(her klasorde `infrared.mp4` ve `infrared.json` olmali).

## Canlı takip (pencere açılır, q: çıkış, boşluk: durdur)
    python uav_track.py --video veri\DIZI\infrared.mp4 --gt veri\DIZI\infrared_gt.txt --detector bright --tracker ours --show --out canli.mp4
Önce etiketi hazırlayın: `python anti_uav_prepare.py veri\DIZI --mod infrared`
`--tracker bytetrack` ile referans yöntem çalışır. `--gt` isteğe bağlıdır.

## Tüm dizilerde karşılaştırma
    python batch_ir.py veri

## Yan yana gösterim
    python demo.py veri\DIZI

## Sonuçlar (Anti-UAV IR, MOTA / kimlik değişimi)
Ayara hiç girmeyen 5 dizi: ByteTrack 60,8 / 25,4; onerilen 65,1 / 13,4.
Sınırlılıklar: dron bina önüne girince başarısız; yalnızca IR kipi gerçek veride denendi; RGB ve YOLO kipleri denenmedi.
