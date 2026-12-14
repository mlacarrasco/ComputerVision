"""
Clase 06 - Ver las fotos del dataset "Fountain" (Open3D)

Solo visualiza los datos, no reconstruye nada.

El dataset trae 33 fotos de una fuente tomadas con una cámara RGB-D (Kinect)
mientras se camina alrededor de ella. Cada foto tiene:
  - imagen color   : 640x480, 3 canales (JPG)
  - mapa de profundidad: 640x480, 16 bits, en milímetros (PNG)
  - pose de cámara  : en scene/key.log (no se usa aquí)

Figura 1: las 33 fotos en una grilla, con su índice (el que se usa en VISTAS).
Figura 2: las vistas elegidas, color arriba y profundidad abajo.

La primera vez Open3D descarga el dataset (~30 MB) a ~/open3d_data.
"""

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image

# Mismas vistas que usa clase_05/vggt_reconstruccion.py
VISTAS = [12,  18, 20, 22]

datos = o3d.data.SampleFountainRGBDImages()
colores = datos.color_paths
profundidades = datos.depth_paths
print(f"{len(colores)} fotos en {colores[0].rsplit('/', 2)[0]}")

img0 = np.array(Image.open(colores[0]))
prof0 = np.array(Image.open(profundidades[0]))
print(f"color: {img0.shape} {img0.dtype}   profundidad: {prof0.shape} {prof0.dtype} "
      f"(foto 0: {prof0[prof0 > 0].min()}-{prof0.max()} mm; 0 = sin dato)")

# ----------------------------------------------------------------------------
# Figura 1: todas las fotos
# ----------------------------------------------------------------------------
n = len(colores)
cols = 7
filas = int(np.ceil(n / cols))
fig, axes = plt.subplots(filas, cols, figsize=(2.4 * cols, 2.0 * filas), layout="constrained")
for i, ax in enumerate(axes.ravel()):
    ax.axis("off")
    if i >= n:
        continue
    ax.imshow(Image.open(colores[i]))
    elegida = i in VISTAS
    ax.set_title(f"{i}", fontsize=11, color="tab:red" if elegida else "black",
                 fontweight="bold" if elegida else "normal")
    if elegida:  # marco rojo en las vistas usadas por VGGT / DUSt3R
        ax.axis("on")
        ax.set_xticks([]); ax.set_yticks([])
        for borde in ax.spines.values():
            borde.set_color("tab:red"); borde.set_linewidth(3)
fig.suptitle(f"Dataset Fountain: {n} fotos (en rojo, las VISTAS {VISTAS})")

# ----------------------------------------------------------------------------
# Figura 2: vistas elegidas, color y profundidad
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(2, len(VISTAS), figsize=(3 * len(VISTAS), 5.2), layout="constrained")
for ax_c, ax_p, i in zip(axes[0], axes[1], VISTAS):
    ax_c.imshow(Image.open(colores[i]))
    ax_c.set_title(f"vista {i}")
    prof = np.array(Image.open(profundidades[i])).astype(float) / 1000.0   # mm -> m
    prof[prof == 0] = np.nan                                               # sin dato
    im = ax_p.imshow(prof, cmap="turbo", vmin=0.5, vmax=4.0)
    ax_c.axis("off"); ax_p.axis("off")
fig.colorbar(im, ax=axes[1], shrink=0.8, label="profundidad (m)")
fig.suptitle("Vistas elegidas: color (arriba) y profundidad del Kinect (abajo, blanco = sin dato)")

plt.show()
