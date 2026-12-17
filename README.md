# IHA Tespit ve Takip (Anti-UAV kizilotesi)

"UAV Hunter" (Zhang vd., Drones, 2024) makalesindeki tespit ve takip hattinin, ag yakalama kismi olmadan,
kendi uygulamamiza donusturulmus ve gelistirilmis hali. Girdi bir kizilotesi (IR) video, cikti kutu ve kimlik
cizilmis video ile her kare icin kutulari iceren bir CSV dosyasidir.

**Web gosterimi:** https://mberilyilmaz.github.io/uav_tracker/ (30 gercek dizi, ByteTrack ile yan yana)

## Ne yapiyor
- **Dedektor (`learned`):** Beyaz top-hat ile parlak lekeler aday olarak cikarilir. Her aday icin 13 ozellik
  hesaplanir ve kucuk bir gradyan artirmali agac modeli (`learned_model.json`) adayin IHA olma olasiligini verir.
- **Takipci (`ours`):** ByteTrack uzerine ivmeli Kalman modeli, guvene duyarli olcum gurultusu ve
  NWD + IoU iliskilendirme (`tracker.py`).
- **Karsilastirma:** `--tracker bytetrack` referans takipciyi calistirir.

## Kurulum
```
pip install -r requirements.txt
```
Python 3.9+ gerekir. Veri seti depoda yoktur, Anti-UAV'dan ayri indirilir (dizi klasorunde `infrared.mp4` ve
`infrared.json` olmali). Dizi klasorlerini `veri\` altina koyun.

## Calistirma
Canli pencere (q: cikis, bosluk: durdur):
```
python uav_track.py --video veri\20190925_111757_1_3\infrared.mp4 --detector learned --tracker ours --gt veri\20190925_111757_1_3\infrared_gt.txt --out canli.mp4 --show
```
`infrared_gt.txt` yoksa once su komutla uretilir:
```
python anti_uav_prepare.py veri\20190925_111757_1_3 --mod infrared
```
ByteTrack ile yan yana karsilastirma videosu:
```
python demo.py veri\20190925_111757_1_7
```
Tum dizilerde toplu degerlendirme (uzun surer):
```
python batch_ir.py veri
```
Web sayfasi icin veri hazirlama ve yerelde acma:
```
pip install imageio-ffmpeg
python site_hazirla.py veri
python -m http.server 8000
```
Sonra tarayicida `http://localhost:8000` adresini acin.

## Olcutler
- **MOTA** = 1 - (FN + FP + IDSW) / etiketli nesne sayisi. 100'e yaklasmasi iyidir.
- **FN:** kacirilan, **FP:** yanlis kutu, **IDSW:** ayni drone'a verilen kimligin degismesi.
- **IoU:** cizilen kutu ile gercek kutunun ortalama ortusmesi. Eslesme esigi IoU >= 0,3.

## Sonuclar (Anti-UAV IR, 30 dizi, 10 kayit oturumu)
Siniflandirici 4 oturumdaki 16 dizide egitildi. Egitimde hic gorulmeyen 6 oturumdan 14 dizi test icin ayrildi.

| Test kumesi (14 dizi) | ByteTrack MOTA / IDSW | Onerilen MOTA / IDSW |
|---|---|---|
| Kural tabanli dedektor | 11,4 / 19,9 | 14,3 / 12,8 |
| **Ogrenilmis dedektor** | 53,0 / 27,5 | **56,5 / 14,6** |

Kazancin buyuk kismi dedektorden gelir. Takipci, ByteTrack'e gore MOTA'yi 3,5 puan artirir ve kimlik degisimini
yaklasik yariya indirir.

## Sinirliliklar
- Drone parlak binalarin onunde cok kucuk ve dusuk kontrastli gorundugunde dedektor adayi uretemez
  (iki test dizisinde MOTA %10'un altinda).
- Test oturumlari ayni veri kumesinden ve ayni sensorden gelir, farkli kamerada sonuc dusebilir.
- Yalnizca IR kipi gercek veride sinanmistir. `yolo` ve gorunur isik (RGB) kipleri sinanmamistir.
- Kamera hareketi telafisi IR kiplerinde kapalidir (kamera drone'u izler).

## Dosyalar
| Dosya | Gorev |
|---|---|
| `uav_track.py` | Ana uygulama (dedektorler + takip + degerlendirme) |
| `tracker.py` | Takipci (Kalman, NWD, kamera telafisi) |
| `learned_model.json` | Egitilmis aday siniflandiricisi |
| `sim_eval.py` | MOTA hesabi ve sentetik deney |
| `anti_uav_prepare.py` | Anti-UAV etiketlerini `gt.txt` bicimine cevirir |
| `batch_ir.py`, `demo.py` | Toplu degerlendirme, yan yana demo |
| `site_hazirla.py`, `index.html` | Web gosterimi |
