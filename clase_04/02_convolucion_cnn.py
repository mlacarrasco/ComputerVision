"""
Clase 04 - Cómo convoluciona una capa de una CNN (Conv2d -> ReLU -> MaxPool)

Diferencias con la convolución clásica del código 01:
  1. NO se voltea el kernel: una CNN hace correlación cruzada.
  2. La entrada tiene VARIOS canales (RGB = 3) y cada filtro también:
     un filtro es un bloque C_in x k x k que suma sobre todos los canales.
  3. Hay VARIOS filtros (C_out): cada uno produce un mapa de activación.
  4. Se suma un sesgo b por filtro, y hay stride y padding.

Para cada filtro k y cada posición (y, x) de la salida:

    salida[k, y, x] = b[k] + Σ_c Σ_i Σ_j  W[k, c, i, j] · entrada[c, y·s + i, x·s + j]

Tamaño de salida:  H_out = (H + 2p - k) // s + 1

En una CNN real los pesos W se APRENDEN; aquí se fijan a mano para ver qué hace
cada filtro. Al final se comprueba que el resultado es igual al de nn.Conv2d.

Instalación: pip install numpy matplotlib pillow torch
Ejecutar:    python clase_04/02_convolucion_cnn.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parent.parent / "data"


def conv2d_cnn(x, W, b, stride=1, padding=0):
    """Capa Conv2d: x (C_in, H, W), W (C_out, C_in, k, k), b (C_out,) -> (C_out, H_out, W_out)."""
    C_out, C_in, k, _ = W.shape
    x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)))   # padding con ceros
    H_out = (x.shape[1] - k) // stride + 1
    W_out = (x.shape[2] - k) // stride + 1
    salida = np.zeros((C_out, H_out, W_out))
    for y in range(H_out):                         # la ventana se desliza sobre la imagen...
        for x_ in range(W_out):
            ventana = x[:, y * stride:y * stride + k, x_ * stride:x_ * stride + k]   # (C_in, k, k)
            salida[:, y, x_] = (W * ventana).sum(axis=(1, 2, 3)) + b   # ...todos los filtros a la vez
    return salida


def relu(x):
    return np.maximum(x, 0)


def maxpool(x, t=2):
    """Max pooling t x t: se queda con el máximo de cada bloque."""
    C, H, W = x.shape
    return x[:, :H // t * t, :W // t * t].reshape(C, H // t, t, W // t, t).max(axis=(2, 4))


# ----------------------------------------------------------------------------
# 1. Ejemplo pequeño: 1 canal, 1 filtro, se ve cada número
# ----------------------------------------------------------------------------
x_mini = np.arange(25.0).reshape(1, 5, 5)
W_mini = np.array([[[[1, 0, -1], [1, 0, -1], [1, 0, -1]]]], dtype=float)
print("Entrada 5x5:\n", x_mini[0])
print("Filtro 3x3 (no se voltea):\n", W_mini[0, 0])
print("Salida stride=1, padding=0 -> 3x3:\n", conv2d_cnn(x_mini, W_mini, np.zeros(1))[0])
print("Salida stride=2, padding=1 -> 3x3:\n", conv2d_cnn(x_mini, W_mini, np.zeros(1), 2, 1)[0])

# ----------------------------------------------------------------------------
# 2. Imagen RGB: entrada (3, H, W) en [0, 1]
# ----------------------------------------------------------------------------
img = Image.open(DATA / "lena.png").convert("RGB").resize((256, 256))
x = np.asarray(img, dtype=float).transpose(2, 0, 1) / 255   # (H, W, 3) -> (3, H, W)

# ----------------------------------------------------------------------------
# 3. Tres filtros de 3 x 3 x 3  ->  W tiene forma (C_out=3, C_in=3, 3, 3)
# ----------------------------------------------------------------------------
sobel_x = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]]) / 8
centro = np.zeros((3, 3)); centro[1, 1] = 1
W = np.stack([
    np.stack([sobel_x] * 3) / 3,                   # bordes verticales (igual en R, G y B)
    np.stack([sobel_x.T] * 3) / 3,                 # bordes horizontales
    np.stack([centro, -centro, 0 * centro]),       # "más rojo que verde": mezcla canales
])
b = np.array([0.0, 0.0, -0.1])                     # el sesgo desplaza el umbral de la ReLU
nombres = ["Bordes verticales", "Bordes horizontales", "Rojo − verde"]

# ----------------------------------------------------------------------------
# 4. Capa: Conv2d -> ReLU -> MaxPool
# ----------------------------------------------------------------------------
z = conv2d_cnn(x, W, b, stride=1, padding=1)
a = relu(z)
p = maxpool(a)
print(f"\nentrada {x.shape} -> conv {z.shape} -> relu {a.shape} -> maxpool {p.shape}")
print(f"Con stride=2: (256 + 2·1 - 3) // 2 + 1 = {conv2d_cnn(x, W, b, 2, 1).shape[1]}")

# Comprobación con PyTorch: mismos pesos -> mismo resultado
try:
    import torch
    conv = torch.nn.Conv2d(3, 3, kernel_size=3, padding=1)
    conv.weight.data = torch.tensor(W, dtype=torch.float32)
    conv.bias.data = torch.tensor(b, dtype=torch.float32)
    z_torch = conv(torch.tensor(x, dtype=torch.float32)[None])[0].detach().numpy()
    print(f"Diferencia máx. con nn.Conv2d: {np.abs(z - z_torch).max():.1e}")
except ImportError:
    print("(PyTorch no instalado: se omite la comparación con nn.Conv2d)")

# ----------------------------------------------------------------------------
# 5. Figura: una fila por filtro
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(3, 5, figsize=(16, 9.5))
ax[0, 0].imshow(img); ax[0, 0].set_title(f"Entrada {x.shape}")
ax[1, 0].imshow(np.clip(z.transpose(1, 2, 0) * 4 + 0.5, 0, 1)); ax[1, 0].set_title("Los 3 mapas como RGB")
for k in range(3):
    lim = np.abs(W[k]).max()
    ax[k, 1].imshow(np.hstack(list(W[k])), cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[k, 1].set_title(f"Filtro {k}: canales R | G | B")
    m = np.abs(z[k]).max()
    ax[k, 2].imshow(z[k], cmap="RdBu_r", vmin=-m, vmax=m); ax[k, 2].set_title(f"{nombres[k]}: conv")
    ax[k, 3].imshow(a[k], cmap="gray"); ax[k, 3].set_title(f"ReLU {a[k].shape}")
    ax[k, 4].imshow(p[k], cmap="gray"); ax[k, 4].set_title(f"MaxPool 2x2 {p[k].shape}")
for a_ in ax.ravel():
    a_.axis("off")
fig.suptitle("Una capa de CNN: cada filtro suma sobre los 3 canales y produce un mapa")
plt.tight_layout()
plt.show()
