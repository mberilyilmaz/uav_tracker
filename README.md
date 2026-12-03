# IHA Takibi: Kamera Hareketi Telafili, NWD Tabanli Gelistirilmis ByteTrack

Zhang vd., "UAV Hunter" (Drones, 2024) makalesinin tespit ve takip kismini temel alan uygulama (ag yakalama kapsam disi).
Takipci: ivmeli Kalman, guvene duyarli olcum gurultusu, NWD tabanli iliskilendirme, kamera hareketi telafisi.

## Kurulum
    pip install -r requirements.txt

## Anti-UAV verisi (bu depoda yok, ayri indirilir)
Anti-UAV300 veri kumesini indirin ve dizi klasorlerini `veri/` altina koyun
(her klasorde `infrared.mp4` ve `infrared.json` olmali).

## Canli takip (pencere acilir, q: cikis, bosluk: durdur)
    python uav_track.py --video veri\DIZI\infrared.mp4 --gt veri\DIZI\infrared_gt.txt --detector bright --tracker ours --show --out canli.mp4
Once etiketi hazirlayin: `python anti_uav_prepare.py veri\DIZI --mod infrared`
`--tracker bytetrack` ile referans yontem calisir. `--gt` istege baglidir.

## Tum dizilerde karsilastirma
    python batch_ir.py veri

## Yan yana gosterim
    python demo.py veri\DIZI

## Sonuclar (Anti-UAV IR, MOTA / kimlik degisimi)
Ayara hic girmeyen 5 dizi: ByteTrack 60,8 / 25,4; onerilen 65,1 / 13,4.
Sinirliliklar: dron bina onune girince basarisiz; yalnizca IR kipi gercek veride denendi; RGB ve YOLO kipleri denenmedi.
