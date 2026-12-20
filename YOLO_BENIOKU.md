# YOLO eğitimi ve testi

Bu bölümde YOLOv8n, Anti-UAV kızılötesi (IR) dizilerinde drone bulmak için eğitilir. Sonra test dizilerinde mevcut `learned` dedektörle karşılaştırılır. Test dizileri eğitimde hiç kullanılmaz.

| Bölüm | Kayıt oturumları |
|---|---|
| Eğitim | 20190925_111757, 20190925_124612, 20190925_200805 |
| Doğrulama | 20190925_193610 |
| Test (sadece `yolo_test.py`) | 20190925_124000, 20190925_134301, 20190926_095902, 20190926_102042, 20190926_111509, 20190926_134054 |

## 1. Hazırlık

1. NVIDIA ekran kartını kontrol edin: komut isteminde (cmd) `nvidia-smi` yazın. Tablo çıkmalı. Kart yoksa 6. adımdaki Colab yolunu kullanın.
2. Python 3.11 veya 3.12 kurun (python.org). Kurulumda **Add Python to PATH** kutusunu işaretleyin.
3. Depoyu indirin:
   ```
   git clone https://github.com/mberilyilmaz/uav_tracker.git
   cd uav_tracker
   ```
   Depo zaten bilgisayarınızdaysa `git pull` yazmanız yeterli.
4. Veriyi indirin: **Releases → veri → `veri.zip`** (yaklaşık 130 MB, 30 dizi, her dizide `infrared.mp4` + `infrared_gt.txt`). Zip'i depo klasörüne çıkarın. Sonuçta `uav_tracker\veri\20190925_111757_1_1\infrared.mp4` gibi yollar oluşmalı.
5. Kütüphaneleri kurun (ilk komut ekran kartlı PyTorch'u kurar, yaklaşık 3 GB):
   ```
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   pip install ultralytics numpy scipy opencv-python
   python -c "import torch; print(torch.cuda.is_available())"
   ```
   Son komut `True` yazmalı. `False` yazarsa ekran kartı sürücüsünü güncelleyin.

## 2. Eğitim verisini üret

```
python yolo_hazirla.py veri
```
Bu komut `yolo_veri/` klasörünü oluşturur. Yaklaşık 3400 eğitim ve 460 doğrulama görüntüsü çıkar.

## 3. Eğit

```
python yolo_egit.py --epoch 30
```
Ekranda `Cihaz: GPU (CUDA)` görünmeli. Eğitim, karta göre yaklaşık 20–60 dakika sürer ve iyileşme durursa erken biter. Bellek hatası alırsanız komutun sonuna `--batch 8` ekleyin. Sonunda klasörde `drone_ir.pt` oluşur.

## 4. Test dizilerinde ölç

```
python yolo_test.py veri --weights drone_ir.pt
```
14 test dizisinde üç dedektörü (`learned`, `yolo`, ikisinin birleşimi) iki takipçiyle (ByteTrack, önerilen) çalıştırır. Ekrana dizi dizi ve ortalama MOTA / IDSW yazdırır, her şeyi `yolo_test_sonuc.json` dosyasına kaydeder.

## 5. Canlı gösterim

```
python uav_track.py --video veri\20190925_134301_1_5\infrared.mp4 --detector yolo --weights drone_ir.pt --tracker ours --gt veri\20190925_134301_1_5\infrared_gt.txt --show
```
`--detector hybrid` ile YOLO ve `learned` kutuları birlikte kullanılır.

## 6. Ekran kartı yoksa: Google Colab

`python yolo_hazirla.py veri` komutunu kendi bilgisayarınızda çalıştırın, oluşan `yolo_veri` klasörünü zip'leyin (`yolo_veri.zip`). colab.research.google.com adresinde `yolo_egitim_colab.ipynb` dosyasını açın, çalışma zamanını **T4 GPU** yapın ve hücreleri sırayla çalıştırın. Sonunda `drone_ir.pt` iner. 4. adımla devam edin.

## Geri gönderilecekler

`drone_ir.pt` ve `yolo_test_sonuc.json`. İsterseniz ikisini de depoya yükleyin (`drone_ir.pt` yaklaşık 6 MB).
