"""
Clase 03 - Procesamiento de imágenes (canales RGB, regiones, binarización)
Fuente: clases/03_procesamiento_Imagenes.pdf

Comandos MATLAB de la clase:
    >> I = imread('lena.jpg');
    >> figure, imshow(I);  size(I)          % 512 512 3
    >> R = I(:,:,1); figure, imshow(R); imhist(R)
    >> rgb = I(266,328,:)                    % valor RGB de un pixel
    >> region = I(255:281, 314:348, 1);      % sub-imagen del canal R
    >> subreg = region(10:20, 15:25);
    >> bin = subreg > 150                    % binarización
"""

import matplotlib.pyplot as  plt
import cv2
import numpy as np


I = cv2.imread('data/lena.png')
I = cv2.cvtColor(I, cv2.COLOR_BGR2RGB)  # OpenCV usa BGR por defecto

print("size(I) =", I.shape)

plt.figure("Lena")
plt.imshow(I)
plt.title("lena.jpg")

# Canal R ------------------------------------------------------------------
R = I[:, :, 0]
plt.figure("Canal R")
plt.subplot(1, 2, 1)
plt.imshow(R, cmap="gray", vmin=0, vmax=255)
plt.title("Canal R de lena")
plt.subplot(1, 2, 2)                      # >> imhist(R)
plt.hist(R.ravel(), bins=256, range=(0, 256), color="k")
plt.title("Histograma del canal R")

# Valor de un pixel (MATLAB base 1 -> Python base 0) -----------------------
rgb = I[266 - 1, 328 - 1, :]
print("rgb = I(266,328,:) ->", rgb)

# Región ------------------------------------------------------------------
region = I[255 - 1:281, 314 - 1:348, 0]   # I(255:281, 314:348, 1)
region_rgb = I[255 - 1:281, 314 - 1:348, :]
print("size(region) =", region.shape)     # 27 x 35
subreg = region[10 - 1:20, 15 - 1:25]     # region(10:20, 15:25)
print("subreg =\n", subreg)

bin_ = subreg > 150                        # >> bin = subreg > 150
print("bin = subreg > 150 =\n", bin_.astype(int))

plt.figure("Regiones", figsize=(10, 3))
for k, (img, t) in enumerate([(region_rgb, "region (RGB)"),
                              (region, "region (canal R)"),
                              (subreg, "subreg"),
                              (bin_, "bin = subreg>150")]):
    plt.subplot(1, 4, k + 1)
    plt.imshow(img, cmap=None if img.ndim == 3 else "gray")
    plt.title(t)
plt.tight_layout()
plt.show()
