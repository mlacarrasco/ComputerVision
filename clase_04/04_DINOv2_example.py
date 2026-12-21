"""
Clase 03 - DINOv2: qué se puede hacer con sus vectores (sin entrenar nada)

DINOv2 es un ViT entrenado SIN etiquetas. Para cada imagen entrega:
    - 1 vector CLS (768)          -> describe la imagen COMPLETA
    - 1 vector por parche (768)   -> describe cada trozo de 14×14 píxeles

Pasos:
  1) Imagen -> vectores
  2) PCA: 768 números -> 3 colores (mismo color = parches parecidos)
  3) Similitud coseno: ¿qué parches se parecen a la cara?
  4) k-means: agrupar los parches en K grupos
  5) CLS: ¿es la misma imagen?

Ejecutar desde la carpeta clase_03.
Instalación: pip install torch transformers scikit-learn pillow matplotlib
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from transformers import AutoImageProcessor, AutoModel

LADO = 448            # 448 / 14 = 32 parches por lado
g = LADO // 14        # 32

proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base", do_center_crop=False,
                                          size={"height": LADO, "width": LADO})
modelo = AutoModel.from_pretrained("facebook/dinov2-base").eval()


# ---------------------------------------------------------------------------
# 1) Imagen -> vectores
# ---------------------------------------------------------------------------
def vectores(img):
    x = proc(images=img.convert("RGB"), return_tensors="pt")["pixel_values"]  # (1, 3, 448, 448)
    with torch.no_grad():
        h = modelo(pixel_values=x).last_hidden_state[0].numpy()               # (1025, 768)
    return h[0], h[1:]                                                        # CLS (768), parches (1024, 768)


img = Image.open("../data/cameraman.png").convert("RGB").resize((LADO, LADO))
cls, parches = vectores(img)
print("CLS:", cls.shape, "  parches:", parches.shape)

# ---------------------------------------------------------------------------
# 2) PCA: cada parche pasa de 768 números a 3, que se usan como R, G, B
# ---------------------------------------------------------------------------
rgb = PCA(3).fit_transform(parches)                     # (1024, 3)
rgb = (rgb - rgb.min(0)) / (rgb.max(0) - rgb.min(0))    # llevar a [0, 1]

# ---------------------------------------------------------------------------
# 3) Similitud coseno: el parche de la cara contra los 1024 parches
# ---------------------------------------------------------------------------
fila, col = 10, 14                                      # parche de la cara en la grilla 32×32
unit = parches / np.linalg.norm(parches, axis=1, keepdims=True)
sim = unit @ unit[fila * g + col]                       # (1024,) valores de -1 a 1

# ---------------------------------------------------------------------------
# 4) k-means: agrupar los 1024 parches en K grupos
# ---------------------------------------------------------------------------
grupos = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(parches)

# Figura: los resultados 2, 3 y 4 vuelven a la grilla de 32×32
fig, ax = plt.subplots(1, 4, figsize=(16, 4.5))
ax[0].imshow(img); ax[0].set_title("Imagen")
ax[0].add_patch(plt.Rectangle((col * 14, fila * 14), 14, 14, fill=False, ec="red", lw=2))
ax[1].imshow(rgb.reshape(g, g, 3)); ax[1].set_title("2) PCA → colores")
ax[2].imshow(sim.reshape(g, g), cmap="inferno"); ax[2].set_title("3) Parecido a la cara (rojo)")
ax[3].imshow(grupos.reshape(g, g), cmap="tab10", vmin=0, vmax=9); ax[3].set_title("4) k-means, K = 4")
for a in ax:
    a.axis("off")
plt.tight_layout()

# ---------------------------------------------------------------------------
# 5) CLS: comparar la imagen con versiones modificadas y con otras imágenes
# ---------------------------------------------------------------------------
otras = {
    "espejo": img.transpose(Image.FLIP_LEFT_RIGHT),
    "rotada 25°": img.rotate(25),
    "lena": Image.open("../data/lena.png"),
    "elon": Image.open("../data/elon.webp"),
}
print("\n5) Similitud coseno del CLS con la imagen original:")
for nombre, otra in otras.items():
    c, _ = vectores(otra)
    s = cls @ c / (np.linalg.norm(cls) * np.linalg.norm(c))
    print(f"   {nombre:<11} {s:.2f}")

plt.show()
