"""
Clase 03 - DINOv2: características visuales autosupervisadas (con cameraman.png)

Referencia: M. Oquab et al., "DINOv2: Learning Robust Visual Features without
            Supervision", TMLR 2024.   https://huggingface.co/docs/transformers/model_doc/dinov2
Instalación: pip install transformers scikit-learn

DINOv2 es un Vision Transformer (ViT) entrenado SIN etiquetas: aprende a que
distintas vistas de una misma imagen produzcan representaciones parecidas.
No sabe qué es "una persona" ni "un trípode", pero sus vectores agrupan las
partes de la imagen que se parecen semánticamente. Es el encoder que usan
Depth Anything V2 (ver 07_depth_anything_por_dentro.py) y muchos otros modelos.

La salida tiene dos tipos de vectores (dinov2-base: 768 dimensiones):

    out.last_hidden_state[:, 0]    token CLS  -> descriptor GLOBAL de la imagen
    out.last_hidden_state[:, 1:]   un vector por parche de 14x14 px -> descriptor LOCAL

Este script muestra qué se puede hacer con ellos, sin entrenar nada:

  1) PCA de los parches -> la imagen vista "con los ojos" de DINOv2
  2) Cada componente principal por separado: separa regiones con significado
  3) Similitud coseno entre parches: "¿qué parches se parecen a este?"
  4) Segmentación no supervisada con k-means sobre los parches
  5) Descriptor global (CLS): invariante a transformaciones, distinto entre imágenes
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageEnhance
from sklearn.cluster import KMeans
from transformers import AutoImageProcessor, AutoModel

DATA = Path(__file__).resolve().parent.parent / "data"
MODELO = "facebook/dinov2-base"
LADO = 448                       # 448 / 14 = 32x32 parches (la entrada por defecto es 224)
K = 5                            # número de segmentos para k-means

# Parches de consulta (x, y) en la imagen original de 512x512
CONSULTAS = {"cara": (225, 160), "abrigo": (80, 380), "trípode": (292, 420), "pasto": (430, 380)}
COLORES = ["red", "lime", "cyan", "yellow"]

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


# ---------------------------------------------------------------------------
# Modelo y extracción de características
# ---------------------------------------------------------------------------
# Por defecto el procesador redimensiona a 256 y RECORTA el centro a 224 (se
# perdería parte de la imagen). Aquí se usa la imagen completa a 448x448.
proc = AutoImageProcessor.from_pretrained(
    MODELO, do_center_crop=False, size={"height": LADO, "width": LADO})
model = AutoModel.from_pretrained(MODELO).to(device).eval()


@torch.no_grad()
def caracteristicas(img):
    """Devuelve (cls, parches): cls (768,), parches (g, g, 768)."""
    entrada = proc(images=img.convert("RGB"), return_tensors="pt").to(device)
    out = model(**entrada)
    h = out.last_hidden_state[0].cpu().numpy()
    g = entrada["pixel_values"].shape[-1] // model.config.patch_size
    return h[0], h[1:].reshape(g, g, -1)


def normalizar(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def a_01(x, p=(1, 99)):
    lo, hi = np.percentile(x, p, axis=0)
    return np.clip((x - lo) / (hi - lo + 1e-8), 0, 1)


def ejes_off(axes):
    for ax in np.ravel(axes):
        ax.axis("off")


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    img = Image.open(DATA / "cameraman.png")
    cls, parches = caracteristicas(img)
    g, _, D = parches.shape
    P = model.config.patch_size
    print(f"Dispositivo: {device}")
    print(f"Imagen {img.size[0]}x{img.size[1]} -> entrada {LADO}x{LADO} -> "
          f"{g}x{g} = {g * g} parches de {P}x{P} px")
    print(f"CLS: ({D},)   parches: {parches.shape}")

    X = parches.reshape(-1, D)
    img_np = np.asarray(img.convert("RGB"))
    ext = (0, img.size[0], img.size[1], 0)       # para superponer mapas gxg sobre la imagen

    # -----------------------------------------------------------------------
    # 1-2) PCA de los parches
    # -----------------------------------------------------------------------
    Xc = X - X.mean(0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = S ** 2 / np.sum(S ** 2)
    pcs = Xc @ Vt[:3].T
    print(f"\n1) PCA: las 3 primeras componentes explican {var[:3].sum():.0%} de la varianza "
          f"({', '.join(f'{v:.0%}' for v in var[:3])})")

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.6), layout="constrained")
    axes[0].imshow(img_np)
    axes[0].set_title("Entrada")
    axes[1].imshow(a_01(pcs).reshape(g, g, 3), interpolation="nearest")
    axes[1].set_title("3 componentes → RGB (mismo color = parecido)", fontsize=10)
    for k in range(3):
        axes[k + 2].imshow(pcs[:, k].reshape(g, g), cmap="coolwarm", interpolation="nearest")
        axes[k + 2].set_title(f"componente {k + 1} ({var[k]:.0%} de la varianza)")
    ejes_off(axes)
    fig.suptitle("1-2) Los vectores de los parches de DINOv2, sin etiquetas ni entrenamiento: "
                 "cada componente separa regiones con significado (persona, cielo, pasto, trípode)")

    # -----------------------------------------------------------------------
    # 3) Similitud coseno entre parches
    # -----------------------------------------------------------------------
    Xn = normalizar(X)
    print("\n3) Similitud coseno con el parche de consulta (media de los 20 más parecidos):")
    fig, axes = plt.subplots(1, len(CONSULTAS) + 1, figsize=(18, 4.4), layout="constrained")
    axes[0].imshow(img_np)
    for ax, ((nombre, (x, y)), col) in zip(axes[1:], zip(CONSULTAS.items(), COLORES)):
        i, j = int(y / img.size[1] * g), int(x / img.size[0] * g)
        q = i * g + j
        sim = (Xn @ Xn[q]).reshape(g, g)
        celda = img.size[0] / g
        for a in (axes[0], ax):
            a.add_patch(plt.Rectangle((j * celda, i * celda), celda, celda,
                                      fill=False, ec=col, lw=2))
        ax.imshow(img_np)
        im = ax.imshow(sim, cmap="inferno", alpha=0.7, vmin=0, vmax=1,
                       extent=ext, interpolation="nearest")
        ax.set_title(f"similares a «{nombre}»")
        print(f"   {nombre:<8} {np.sort(sim.ravel())[-21:-1].mean():.2f}")
    axes[0].set_title("Parches de consulta")
    fig.colorbar(im, ax=axes, fraction=0.012, label="similitud coseno")
    ejes_off(axes)
    fig.suptitle("3) ¿Qué parches se parecen a este? (el abrigo encuentra todo el abrigo, "
                 "el trípode todo el trípode)")

    # -----------------------------------------------------------------------
    # 4) Segmentación no supervisada: k-means sobre los parches
    # -----------------------------------------------------------------------
    etiquetas = KMeans(K, n_init=10, random_state=0).fit_predict(Xn).reshape(g, g)
    # Comparación: k-means sobre los PÍXELES de cada parche (intensidad cruda)
    gris = np.asarray(img.convert("L").resize((g * P, g * P)), dtype=np.float32) / 255
    bloques = gris.reshape(g, P, g, P).transpose(0, 2, 1, 3).reshape(g * g, -1)
    etiq_pix = KMeans(K, n_init=10, random_state=0).fit_predict(bloques).reshape(g, g)
    print(f"\n4) k-means con K={K} sobre los {g * g} parches")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    axes[0].imshow(img_np)
    axes[0].set_title("Entrada")
    for ax, e, t in [(axes[1], etiq_pix, f"k-means sobre píxeles ({P * P} valores)\n"
                                         "agrupa por brillo"),
                     (axes[2], etiquetas, f"k-means sobre DINOv2 ({D} valores)\n"
                                         "agrupa por significado")]:
        ax.imshow(img_np)
        ax.imshow(e, cmap="tab10", vmin=0, vmax=9, alpha=0.55, extent=ext,
                  interpolation="nearest")
        ax.set_title(t)
    ejes_off(axes)
    fig.suptitle(f"4) Segmentación no supervisada en {K} grupos")

    # -----------------------------------------------------------------------
    # 5) Descriptor global (CLS): ¿es la misma imagen?
    # -----------------------------------------------------------------------
    rng = np.random.default_rng(0)
    ruido = np.clip(np.asarray(img, np.float32) + rng.normal(0, 40, img.size[::-1]), 0, 255)
    variantes = {
        "espejo": img.transpose(Image.FLIP_LEFT_RIGHT),
        "rotada 25°": img.rotate(25, resample=Image.BICUBIC, fillcolor=128),
        "recorte 60%": img.crop((60, 60, 367, 367)),
        "ruido σ=40": Image.fromarray(ruido.astype(np.uint8)),
        "oscura": ImageEnhance.Brightness(img).enhance(0.35),
        "lena": Image.open(DATA / "lena.png"),
        "elon": Image.open(DATA / "elon.webp"),
    }
    print("\n5) Similitud coseno del token CLS con la imagen original:")
    cls_n = normalizar(cls)
    sims = {}
    for nombre, v in variantes.items():
        sims[nombre] = float(normalizar(caracteristicas(v)[0]) @ cls_n)
        print(f"   {nombre:<12} {sims[nombre]:.2f}")

    fig = plt.figure(figsize=(17, 6), layout="constrained")
    for k, (nombre, v) in enumerate(variantes.items()):
        ax = fig.add_subplot(2, len(variantes), k + 1)
        ax.imshow(v.convert("RGB"))
        ax.set_title(nombre, fontsize=10)
        ax.axis("off")
    ax = fig.add_subplot(2, 1, 2)
    misma = len(variantes) - 2
    colores = ["tab:green"] * misma + ["tab:red"] * 2
    barras = ax.bar(list(sims), list(sims.values()), color=colores)
    ax.bar_label(barras, fmt="%.2f")
    ax.set_ylim(-0.1, 1.1)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("similitud coseno del CLS")
    ax.set_title("5) Verde: la MISMA imagen transformada.  Rojo: OTRA imagen.")
    ax.grid(axis="y", alpha=0.3)
    plt.show()
