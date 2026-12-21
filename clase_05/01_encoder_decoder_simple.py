"""
Clase 04 - Encoder-decoder en su forma más simple
=================================================

Tarea: encontrar el círculo en una imagen con ruido (segmentación).
Segmentar = decidir, para CADA píxel, si pertenece al objeto (1) o al fondo (0).

    imagen 1×32×32 --ENCODER--> latente 32×8×8 --DECODER--> máscara 1×32×32
                   (comprime: ¿qué hay?)        (expande: ¿dónde está?)

Notación de tamaños: canales × alto × ancho (C×H×W).
Entrena en CPU en pocos segundos.
"""
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# 1. DATOS: imagen = círculo brillante + ruido;  objetivo = máscara del círculo
# ---------------------------------------------------------------------------
def generar_datos(n, size=32):
    """Devuelve n imágenes con ruido y sus máscaras binarias, ambas (n, 1, 32, 32)."""
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    cx, cy = torch.randint(8, size - 8, (2, n, 1, 1))     # centro aleatorio
    r = torch.randint(4, 9, (n, 1, 1))                     # radio entre 4 y 8 píxeles
    mascara = (((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2).float()   # 1 dentro, 0 fuera
    imagen = 0.7 * mascara + 0.3 * torch.rand(n, size, size)          # fondo en [0, 0.3), círculo en [0.7, 1)
    return imagen.unsqueeze(1), mascara.unsqueeze(1)                  # agrega el eje de canal


x_train, m_train = generar_datos(2000)   # para ajustar los pesos
x_test, m_test = generar_datos(200)      # imágenes NUEVAS, solo para evaluar

# ---------------------------------------------------------------------------
# 2. ENCODER: reduce la resolución a la mitad en cada capa y aumenta los canales
#    salida = floor((entrada + 2·padding − kernel) / stride) + 1
# ---------------------------------------------------------------------------
encoder = nn.Sequential(
    nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),    # 1×32×32  -> 16×16×16
    nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # 16×16×16 -> 32×8×8
)

# ---------------------------------------------------------------------------
# 3. DECODER: duplica la resolución en cada capa y reduce los canales
#    salida = (entrada − 1)·stride − 2·padding + kernel
# ---------------------------------------------------------------------------
decoder = nn.Sequential(
    nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1), nn.ReLU(),  # 32×8×8   -> 16×16×16
    nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),              # 16×16×16 -> 1×32×32
)   # sin sigmoid al final: la red entrega "logits" (puntajes sin acotar)

modelo = nn.Sequential(encoder, decoder)

# Verificar las dimensiones antes de entrenar
with torch.no_grad():
    z = encoder(x_test[:1])
    print("entrada :", tuple(x_test[:1].shape))       # (1, 1, 32, 32)
    print("latente :", tuple(z.shape))                # (1, 32, 8, 8)
    print("salida  :", tuple(decoder(z).shape))       # (1, 1, 32, 32)
print("parámetros entrenables:", sum(p.numel() for p in modelo.parameters()))

# ---------------------------------------------------------------------------
# 4. ENTRENAR: comparar la salida con la máscara real, píxel a píxel
# ---------------------------------------------------------------------------
opt = torch.optim.Adam(modelo.parameters(), lr=1e-2)
perdida = nn.BCEWithLogitsLoss()        # aplica sigmoid + entropía cruzada binaria de forma estable

for paso in range(300):
    i = torch.randint(0, len(x_train), (64,))           # 1) minibatch de 64 imágenes al azar
    logits = modelo(x_train[i])                         # 2) predecir
    lo =logits[0,:,:,:].squeeze().detach().numpy()
    loss = perdida(logits, m_train[i])                  # 3) comparar con la máscara
    opt.zero_grad()                                     #    borrar gradientes anteriores
    loss.backward()                                     # 4) calcular gradientes
    opt.step()                                          # 5) actualizar pesos
    if paso % 50 == 0 or paso == 299:
        print(f"paso {paso:3d}   pérdida {loss.item():.4f}")

# ---------------------------------------------------------------------------
# 5. EVALUAR en imágenes que la red nunca vio
#    probabilidad = sigmoid(logit);  máscara predicha = probabilidad ≥ 0.5
#    IoU = |predicho ∩ real| / |predicho ∪ real|   (1 = perfecto, 0 = sin solape)
# ---------------------------------------------------------------------------
with torch.no_grad():
    z = encoder(x_test)                                 # (200, 32, 8, 8)
    prob = torch.sigmoid(decoder(z))                    # (200, 1, 32, 32), valores en (0, 1)
    pred = (prob >= 0.5).float()                        # decisión binaria por píxel

interseccion = (pred * m_test).sum(dim=(1, 2, 3))
union = torch.logical_or(pred.bool(), m_test.bool()).sum(dim=(1, 2, 3))
iou = interseccion / union
print(f"IoU promedio en {len(x_test)} imágenes de prueba: {iou.mean():.3f}")

# ---------------------------------------------------------------------------
# 6. VISUALIZAR el recorrido de 3 imágenes de prueba
# ---------------------------------------------------------------------------
columnas = [("1. entrada\n1×32×32", x_test[:3, 0]),
            ("2. latente 32×8×8\n(promedio de canales)", z[:3].mean(1)),
            ("3. probabilidad\nsigmoid(logits)", prob[:3, 0]),
            ("4. predicción\n(umbral 0.5)", pred[:3, 0]),
            ("5. máscara real", m_test[:3, 0])]
fig, ax = plt.subplots(3, 5, figsize=(11, 7))
for j, (titulo, imgs) in enumerate(columnas):
    ax[0, j].set_title(titulo, fontsize=10)
    for k in range(3):
        ax[k, j].imshow(imgs[k], cmap="gray", vmin=0 if j != 1 else None, vmax=1 if j != 1 else None)
        ax[k, j].axis("off")
for k in range(3):
    ax[k, 3].text(0.5, -0.08, f"IoU = {iou[k]:.2f}", transform=ax[k, 3].transAxes,
                  ha="center", va="top", fontsize=9)
fig.suptitle("ENCODER (comprime)  →  latente  →  DECODER (expande)")
plt.tight_layout()
plt.show()
