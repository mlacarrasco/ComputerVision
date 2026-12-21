"""
Clase 04 - Derivadas en x e y por convolución (Sobel)

La derivada en x de una imagen I(x, y) se aproxima con la diferencia central

    dI/dx ≈ [ I(x+1, y) - I(x-1, y) ] / 2   ->   convolución con d = [1, 0, -1] / 2

Para no amplificar el ruido se suaviza en la otra dirección con s = [1, 2, 1] / 4:

    Kx = s (en y) ⊗ d (en x)        Ky = d (en y) ⊗ s (en x)

Con Gx = I * Kx y Gy = I * Ky:
  - magnitud del borde      |∇I| = sqrt(Gx² + Gy²)
  - derivada direccional    D_θ I = cos(θ)·Gx + sin(θ)·Gy

Nota: nn.Conv2d (PyTorch) hace correlación (sin voltear el kernel);
aquí se implementa la convolución verdadera.

Instalación: pip install numpy matplotlib pillow
Ejecutar:    python clase_04/01_convolucion_derivadas.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "data"
THETA = 45                                         # dirección de la derivada direccional (grados)


def convolucion2d(img, K):
    """Convolución 2D 'same': voltea el kernel y lo desliza sobre la imagen."""
    K = K[::-1, ::-1]                              # convolución = correlación con K volteado
    ph, pw = K.shape[0] // 2, K.shape[1] // 2
    pad = np.pad(img, ((ph, ph), (pw, pw)), mode="reflect")
    H, W = img.shape
    salida = np.zeros_like(img)
    for i, j in np.ndindex(K.shape):               # se recorre el kernel, no la imagen
        salida += K[i, j] * pad[i:i + H, j:j + W]
    return salida


# 1. Imagen en grises, valores en [0, 1]
I = np.asarray(Image.open(DATA / "cameraman.png").convert("L"), dtype=float) / 255

# 2. Kernels de Sobel: deriva en una dirección, suaviza en la otra
d = np.array([1, 0, -1]) / 2
s = np.array([1, 2, 1]) / 4
Kx, Ky = np.outer(s, d), np.outer(d, s)
print("Kx * 8 =\n", Kx * 8, "\nKy * 8 =\n", Ky * 8)

# 3. Gradiente, magnitud y derivada direccional
Gx = convolucion2d(I, Kx)                          # > 0: se aclara hacia la derecha
Gy = convolucion2d(I, Ky)                          # > 0: se aclara hacia abajo
magnitud = np.sqrt(Gx**2 + Gy**2)
t = np.radians(THETA)
D_theta = np.cos(t) * Gx + np.sin(t) * Gy

# Comprobación: en la rampa I = x debe dar Gx = 1, Gy = 0
rampa = np.tile(np.arange(20.0), (20, 1))
print(f"Rampa: Gx = {convolucion2d(rampa, Kx)[10, 10]:.2f}, Gy = {convolucion2d(rampa, Ky)[10, 10]:.2f}")

# 4. Figura
lim = np.percentile(magnitud, 99)                  # ignora el 1 % más extremo
signo = dict(cmap="RdBu_r", vmin=-lim, vmax=lim)
paneles = [
    (I,        "Imagen I",                          dict(cmap="gray")),
    (Kx,       "Kernel Kx",                         dict(cmap="RdBu_r")),
    (Ky,       "Kernel Ky",                         dict(cmap="RdBu_r")),
    (magnitud, "|∇I| = √(Gx² + Gy²)",               dict(cmap="gray", vmax=lim)),
    (Gx,       "Gx = I * Kx (bordes verticales)",   signo),
    (Gy,       "Gy = I * Ky (bordes horizontales)", signo),
    (D_theta,  f"D_θ I  (θ = {THETA}°)",            signo),
    (I,        "Gradiente ∇I = (Gx, Gy)",           dict(cmap="gray")),
]
fig, ax = plt.subplots(2, 4, figsize=(15, 7.5))
for a, (img, titulo, kw) in zip(ax.ravel(), paneles):
    a.imshow(img, **kw)
    a.set_title(titulo)
    a.axis("off")

# Flechas del gradiente (una cada 16 px): apuntan hacia lo más claro
p = 16
yy, xx = np.mgrid[0:I.shape[0]:p, 0:I.shape[1]:p]
ax[1, 3].quiver(xx, yy, Gx[::p, ::p], Gy[::p, ::p], color="red",
                angles="xy", scale_units="xy", scale=0.008, width=0.004)

fig.suptitle("Derivadas por convolución: rojo = positiva, azul = negativa")
plt.tight_layout()
plt.show()
