from pathlib import Path

from ultralytics import YOLO

CODE_DIR = Path(__file__).resolve().parent.parent     # carpeta code/
RUNS_DIR = Path(__file__).resolve().parent / "runs"   # resultados en clase_04/runs

# Modelo preentrenado en COCO
model = YOLO(CODE_DIR / "yolo26n.pt")

# Fine-tuning. coco8.yaml es un dataset de ejemplo de Ultralytics (8 imágenes)
# que se descarga automáticamente. Para usar uno propio, reemplazar por la
# ruta a su .yaml (ver formato en la documentación de Ultralytics).
model.train(data="coco8.yaml", epochs=3, imgsz=640, project=str(RUNS_DIR))

# Inferencia sobre una imagen del curso
results = model(CODE_DIR / "data" / "elon.webp")
for r in results:
    for box in r.boxes:
        print(f"{r.names[int(box.cls)]:>12s}  conf={float(box.conf):.2f}  "
              f"xyxy={box.xyxy[0].tolist()}")
    r.show()                                          # ventana con las detecciones
    r.save(filename=str(RUNS_DIR / "elon_detecciones.jpg"))

# Exportar (ONNX, TensorRT, TFLite...). Requiere: pip install onnx
# model.export(format="onnx")
