"""
Clase 03 - DINOv2 mínimo: segmentar una imagen con k-means

Idea: DINOv2 convierte cada parche de 14×14 píxeles en un vector de 768
números. Parches que muestran "lo mismo" (abrigo, pasto, cielo) tienen
vectores parecidos. k-means agrupa esos vectores sin ninguna etiqueta.

Instalación: pip install torch transformers scikit-learn pillow matplotlib
"""
import matplotlib.pyplot as plt
import torch
from PIL import Image
from sklearn.cluster import KMeans
from transformers import AutoImageProcessor, AutoModel

import pillow_heif
pillow_heif.register_heif_opener()                 # permite abrir fotos .HEIC del iPhone

K = 6          # número de grupos
LADO = 448     # 448 / 14 = 32 parches por lado

from pathlib import Path
AQUI = Path(__file__).resolve().parent


# 1. Imagen
# img = Image.open("../data/cameraman.png").convert("RGB")
img = Image.open("../data/"+ "IMG_1442.HEIC").convert("RGB")     # ruta relativa a la carpeta actual

# 2. Modelo DINOv2 (preentrenado, no se entrena nada)
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base", do_center_crop=False,
                                          size={"height": LADO, "width": LADO})
modelo = AutoModel.from_pretrained("facebook/dinov2-base").eval()

# 3. Imagen -> tensor (redimensiona y normaliza)
# return_tensors: "pt" = PyTorch, "np" = NumPy, None = lista de imágenes.
x = proc(images=img, return_tensors="pt")["pixel_values"]
print("entrada:", tuple(x.shape))                  # (1, 3, 448, 448)

# 4. Pasar por la red: un vector por token
with torch.no_grad():
    h = modelo(pixel_values=x).last_hidden_state[0]
print("salida :", tuple(h.shape))                  # (1025, 768) = 1 CLS + 32×32 parches

# 5. Quitar el token CLS: quedan los 1024 parches
parches = h[1:].numpy()                            # (1024, 768)

# 6. k-means: agrupar los 1024 vectores en K grupos
etiquetas = KMeans(K, n_init=10, random_state=0).fit_predict(parches)
print("grupos :", etiquetas[:10], "...")           # un número de grupo por parche

# 7. Volver a la grilla de 32×32 y mostrar
g = LADO // 14
mapa = etiquetas.reshape(g, g)

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(img.resize((LADO, LADO)))
ax[0].set_title("Imagen")
ax[1].imshow(img.resize((LADO, LADO)))
ax[1].imshow(mapa, cmap="tab10", vmin=0, vmax=9, alpha=0.6,
             extent=(0, LADO, LADO, 0), interpolation="nearest")
ax[1].set_title(f"k-means con K = {K} sobre los parches de DINOv2")
for a in ax:
    a.axis("off")
plt.tight_layout()
plt.show()
