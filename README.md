# İHA'lara Karşı Savunma İçin Kızılötesi Videolarda Geliştirilmiş Tespit ve Takip Yöntemleri

"UAV Hunter" (Zhang vd., Drones, 2024) makalesindeki tespit ve takip hattinin, ag yakalama kismi olmadan,
kendi uygulamamiza donusturulmus ve gelistirilmis hali. Girdi bir kizilotesi (IR) video, cikti kutu ve kimlik
cizilmis video ile her kare icin kutulari iceren bir CSV dosyasidir.

**Web gosterimi:** https://mberilyilmaz.github.io/uav_tracker/ (30 gercek dizi, YOLO dedektoru, ByteTrack ile yan yana)

## Ne yapiyor
- **Takipci (`ours`, `tracker.py`):** ByteTrack uzerine ivmeli Kalman modeli, guvene duyarli olcum gurultusu ve
  NWD + IoU iliskilendirme. `--tracker bytetrack` referans takipciyi calistirir.
- **Dedektorler (`--detector`):**
  - `yolo`: YOLOv8n, Anti-UAV'in resmi egitim bolumuyle egitildi (`drone_ir.pt`). **En iyi sonuc.**
  - `learned`: top-hat adaylari + gradyan artirmali agac suzgeci (`learned_model.json`). Ekran karti gerekmez.
  - `multi`: suru videolari icin kucuk hedef dedektoru (`coklu.py`, `multi_model.json`).
  - `bright`, `motion`: eski kural tabanli kipler. `hybrid`: yolo + learned birlesimi (artik onerilmez).

## Kurulum
```
pip install -r requirements.txt
```
Python 3.9+ gerekir. `yolo` kipi icin ekran karti onerilir; ekran kartli PyTorch:
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```
Test videolari (30 dizi) Releases > veri > `veri.zip` icindedir; depo klasorune cikarin (`veri\<dizi>\infrared.mp4`).

## Calistirma
Canli pencere (q: cikis, bosluk: durdur):
```
python uav_track.py --video veri\20190926_134054_1_5\infrared.mp4 --detector yolo --weights drone_ir.pt --tracker ours --gt veri\20190926_134054_1_5\infrared_gt.txt --show
```
Ekran karti yoksa `--detector learned` kullanin (agirlik dosyasi gerekmez).

Coklu IHA (suru) videosu (videolar depoda yok; 4. Anti-UAV yarismasi Track-3 egitim setinden `multi\` klasorune cikarilir):
```
python uav_track.py --video multi\MultiUAV-210.mp4 --gt multi\MultiUAV-210.txt --detector multi --show
```

## YOLO'yu yeniden egitmek
1. Anti-UAV-RGBT veri setini indirin (https://github.com/ZhaoJ9014/Anti-UAV, Anti-UAV300).
2. Resmi egitim ve dogrulama bolumlerinden goruntu uretin. Test dizilerimizin geldigi 6 kayit oturumu otomatik cikarilir:
   ```
   python yolo_hazirla_resmi.py Anti-UAV-RGBT.zip
   ```
3. Egitin ve test edin:
   ```
   python yolo_egit.py --data yolo_veri_resmi/data.yaml --epoch 25 --workers 0
   python yolo_test.py veri --weights drone_ir.pt
   ```

## Kac veriyle egitildi
| Dedektor | Egitim verisi |
|---|---|
| `yolo` | Resmi egitim bolumu: 160 dizi, dogrulama: 67 dizi (egitim bolumu 27 kayit oturumu, iki gun; test oturumlarimizla cakisma yok). Hedefli karelerin her 20.'si: **7449 egitim + 2067 dogrulama goruntusu**. RTX 3050 Ti'de yaklasik 1 saat. |
| `learned` | 4 kayit oturumundan 16 dizi (aday duzeyinde) |
| `multi` | 4. Anti-UAV yarismasi (Track-3) egitim videolarindan 30 dizi |

## Olcutler
- **MOTA** = 1 - (FN + FP + IDSW) / etiketli nesne sayisi. 100'e yaklasmasi iyidir.
- **FN:** kacirilan, **FP:** yanlis kutu, **IDSW:** ayni drone'a verilen kimligin degismesi.
- Eslesme esigi IoU >= 0,3 (suru deneyinde, kutu cizim farklari nedeniyle, merkez uzakligi <= 8 piksel).

## Sonuclar

### Tek IHA (Anti-UAV IR, 14 test dizisi, 6 kayit oturumu, egitimde hic kullanilmadi)
| Dedektor | ByteTrack MOTA / IDSW | Onerilen MOTA / IDSW |
|---|---|---|
| Kural tabanli (`bright`) | 11,4 / 19,9 | 14,3 / 12,8 |
| Ogrenilmis (`learned`) | 53,0 / 27,5 | 56,5 / 14,6 |
| **YOLOv8n (`yolo`)** | 76,3 / 24,4 | **79,2 / 12,7** |

YOLO 30 dizinin hicbirini egitimde gormedi; 30 dizinin tamaminda ortalama: ByteTrack 65,5 / 23,7,
onerilen 67,4 / 15,7. Ayni dedektorle onerilen takipci kimlik degisimini yaklasik yariya indirir.

### Coklu IHA (karede 5-49 IHA, 30 test dizisi)
| Test kumesi | ByteTrack MOTA / IDSW | Onerilen MOTA / IDSW |
|---|---|---|
| Tumu (30) | 39,3 / 174,8 | 38,4 / 107,6 |
| Gokyuzu/orman (22) | 60,0 / 220,5 | 58,8 / 129,2 |
| Bina onu (8) | -17,7 / 49,1 | -17,5 / 48,0 |

MOTA ayni duzeyde, toplam kimlik degisimi %38 daha az.

## Sinirliliklar
- Drone parlak binalarin onunde cok kucuk gorundugunde (124000 oturumu) YOLO da zorlanir.
- Suru deneyinde bina onu sahnelerde `multi` dedektoru basarisizdir (egitimde bu sahne yoktu).
- Gorunur isik (RGB) kipi gercek veride sinanmamistir.
- Kamera hareketi telafisi IR kiplerinde kapalidir (kamera drone'u izler).

## Dosyalar
| Dosya | Gorev |
|---|---|
| `uav_track.py` | Ana uygulama (dedektorler + takip + degerlendirme) |
| `tracker.py` | Takipci (Kalman, NWD, kamera telafisi) |
| `drone_ir.pt` | Egitilmis YOLOv8n agirligi |
| `learned_model.json` | Ogrenilmis aday siniflandiricisi |
| `coklu.py`, `multi_model.json` | Suru dedektoru |
| `coklu_test.py`, `merkez_eval.py` | Suru deneyi ve merkez uzakligiyla MOTA |
| `yolo_hazirla_resmi.py`, `yolo_egit.py`, `yolo_test.py` | YOLO verisi, egitimi ve testi |
| `yolo_test_sonuc.json`, `site_yolo_sonuc.json` | YOLO test sonuclari (14 ve 30 dizi) |
| `sim_eval.py` | MOTA hesabi ve sentetik deney |
| `anti_uav_prepare.py` | Anti-UAV etiketlerini `gt.txt` bicimine cevirir |
| `site_yolo.py`, `index.html`, `site/` | Web gosterimi |
