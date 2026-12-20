"""YOLO'yu IR dizilerinde egitir.   python yolo_egit.py [--epoch 30] [--model yolov8n.pt]
Ekran karti varsa (CUDA) otomatik kullanilir, yoksa islemcide calisir (cok yavas olur)."""
import argparse, shutil
from ultralytics import YOLO
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="yolo_veri/data.yaml"); ap.add_argument("--model", default="yolov8n.pt")
ap.add_argument("--epoch", type=int, default=30); ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--workers", type=int, default=2)
a = ap.parse_args()
cihaz = 0 if torch.cuda.is_available() else "cpu"
print("Cihaz:", "GPU (CUDA)" if cihaz == 0 else "CPU (yavas)")
m = YOLO(a.model)
r = m.train(data=a.data, epochs=a.epoch, imgsz=a.imgsz, batch=a.batch, device=cihaz, workers=a.workers,
            project="yolo_egitim", name="drone_ir", exist_ok=True, patience=10, plots=False, seed=0)
best = str(r.save_dir) + "/weights/best.pt"
shutil.copy(best, "drone_ir.pt")
print("Kaydedildi: drone_ir.pt")
