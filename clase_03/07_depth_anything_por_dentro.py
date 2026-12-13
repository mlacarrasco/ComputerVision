"""
Clase 03 - Depth Anything V2 por dentro: ¿qué hace el transformer?

Complemento de 05_depth_anything_v2.py. Allí el modelo se usa como caja negra:

        salida = modelo(**entrada)

Aquí se abre esa caja y se muestran, con figuras, los resultados intermedios:

  PASO 1  Tokenización
          La imagen se corta en parches de 14x14 px. Cada parche se convierte
          en un vector de 384 números (un "token"). La imagen pasa a ser una
          SECUENCIA de tokens, como las palabras de una frase.

  PASO 2  Self-attention (encoder ViT DINOv2, 12 bloques, 6 cabezas)
          En cada bloque, cada token calcula cuánto debe "mirar" a todos los
          demás:   A = softmax(Q·Kᵀ / √d)
          Se muestra la fila de A de algunos parches (¿a quién mira?) y la
          DISTANCIA MEDIA de atención por cabeza: a diferencia de una CNN,
          el transformer puede mirar lejos desde la primera capa.
          Detalle curioso: en el bloque 1 casi toda la atención cae en un
          mismo parche ("attention sink"): la red usa ese token como depósito
          cuando no necesita mezclar información. Desde el bloque 4 la
          atención se vuelve local y luego se extiende al objeto completo.

  PASO 3  Representaciones intermedias
          Las salidas de los bloques 3, 6, 9 y 12 (las que usa el decoder)
          se proyectan a 3 componentes con PCA y se ven como imagen RGB:
          regiones con el mismo color tienen tokens parecidos.

  PASO 4  Decoder DPT (convolucional, como el decoder de una U-Net)
          "Reassemble": los tokens vuelven a ser mapas 2D a 4 escalas.
          "Fusion": se combinan de la escala gruesa a la fina.
          "Head": convoluciones finales -> 1 canal de profundidad.

Referencias:
  Dosovitskiy et al., "An Image is Worth 16x16 Words" (ViT), ICLR 2021.
  Oquab et al., "DINOv2", TMLR 2024.
  Ranftl et al., "Vision Transformers for Dense Prediction" (DPT), ICCV 2021.
  Yang et al., "Depth Anything V2", NeurIPS 2024.
"""

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODELO = "depth-anything/Depth-Anything-V2-Small-hf"

# Parches "consulta" (x, y en la imagen original de 640x480) cuya atención se mostrará
CONSULTAS = {
    "silla": (440, 160),
    "piso cercano": (250, 440),
    "pared": (560, 70),
    "ladrillos (exterior)": (25, 200),
}
COLORES = ["red", "lime", "cyan", "yellow"]
CAPAS = [1, 4, 8, 12]              # bloques del ViT que se muestran (1 = el primero)


# ---------------------------------------------------------------------------
# Utilidades de visualización
# ---------------------------------------------------------------------------
def pca_rgb(feat):
    """feat: (C, h, w) -> imagen RGB (h, w, 3) con las 3 primeras componentes PCA."""
    C, h, w = feat.shape
    X = feat.reshape(C, -1).T
    X = X - X.mean(0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    Y = X @ Vt[:3].T
    lo, hi = np.percentile(Y, [1, 99], axis=0)
    return np.clip((Y - lo) / (hi - lo + 1e-8), 0, 1).reshape(h, w, 3)


def superponer(ax, img, mapa, titulo):
    ax.imshow(img)
    ax.imshow(mapa, cmap="inferno", alpha=0.6,
              extent=(0, img.shape[1], img.shape[0], 0), interpolation="bilinear")
    ax.set_title(titulo, fontsize=9)
    ax.axis("off")


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    datos = o3d.data.SampleRedwoodRGBDImages()
    rgb = Image.open(datos.color_paths[0]).convert("RGB")

    procesador = AutoImageProcessor.from_pretrained(MODELO)
    # "eager" = atención calculada explícitamente, para poder devolver la matriz A
    modelo = AutoModelForDepthEstimation.from_pretrained(
        MODELO, attn_implementation="eager").eval()
    cfg = modelo.config.backbone_config

    # Ganchos (hooks) para capturar las salidas del decoder DPT
    capturas = {}
    modelo.neck.reassemble_stage.register_forward_hook(
        lambda m, i, o: capturas.__setitem__("reassemble", o))
    modelo.neck.fusion_stage.register_forward_hook(
        lambda m, i, o: capturas.__setitem__("fusion", o))

    entrada = procesador(images=rgb, return_tensors="pt")
    with torch.no_grad():
        salida = modelo(**entrada, output_attentions=True, output_hidden_states=True)

    # -----------------------------------------------------------------------
    # PASO 1: tokenización
    # -----------------------------------------------------------------------
    pix = entrada["pixel_values"][0]                       # (3, H, W) normalizada
    H, W = pix.shape[1:]
    P = cfg.patch_size
    gh, gw = H // P, W // P
    N = gh * gw
    img_red = np.asarray(rgb.resize((W, H), Image.BICUBIC))  # imagen tal como entra a la red

    print(f"Imagen original {rgb.width}x{rgb.height} -> entrada a la red {W}x{H}")
    print(f"PASO 1  parches de {P}x{P} px -> grilla {gw}x{gh} = {N} tokens "
          f"(+1 token CLS), cada uno de {cfg.hidden_size} dimensiones")
    print(f"        cada parche tiene {P}*{P}*3 = {P * P * 3} números -> proyección lineal "
          f"a {cfg.hidden_size}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    axes[0].imshow(img_red)
    for x in range(0, W + 1, P):
        axes[0].axvline(x - 0.5, color="w", lw=0.3)
    for y in range(0, H + 1, P):
        axes[0].axhline(y - 0.5, color="w", lw=0.3)
    axes[0].set_title(f"Paso 1: la imagen se corta en {gw}x{gh} = {N} parches de {P}x{P} px")
    axes[0].axis("off")
    # Embedding de los parches (salida de la proyección, antes de los bloques)
    emb = salida.hidden_states[0][0, 1:].numpy().T.reshape(-1, gh, gw)
    axes[1].imshow(pca_rgb(emb), interpolation="nearest")
    axes[1].set_title(f"Cada parche → un vector de {cfg.hidden_size} números (PCA a RGB)\n"
                      "antes de la atención: solo describe su propio contenido", fontsize=10)
    axes[1].axis("off")
    plt.tight_layout()

    # -----------------------------------------------------------------------
    # PASO 2: self-attention
    # -----------------------------------------------------------------------
    att = [a[0].numpy() for a in salida.attentions]        # 12 x (6, 1+N, 1+N)
    print(f"\nPASO 2  {len(att)} bloques de self-attention, {att[0].shape[0]} cabezas; "
          f"matriz A de {att[0].shape[1]}x{att[0].shape[2]} por cabeza")

    def indice_token(x, y):
        """Pixel de la imagen ORIGINAL -> índice del token (sin contar CLS)."""
        fx, fy = x * W / rgb.width, y * H / rgb.height
        return int(fy // P) * gw + int(fx // P)

    fig, axes = plt.subplots(len(CONSULTAS), len(CAPAS) + 1, figsize=(15, 2.7 * len(CONSULTAS)))
    for f, ((nombre, (x, y)), col) in enumerate(zip(CONSULTAS.items(), COLORES)):
        q = indice_token(x, y)
        axes[f, 0].imshow(img_red)
        axes[f, 0].add_patch(plt.Rectangle(((q % gw) * P, (q // gw) * P), P, P,
                                           fill=False, ec=col, lw=2))
        axes[f, 0].set_title(f"consulta: {nombre}", fontsize=9, color="k")
        axes[f, 0].axis("off")
        for c, capa in enumerate(CAPAS):
            fila = att[capa - 1][:, 1 + q, 1:].mean(0)     # promedio de las cabezas
            superponer(axes[f, c + 1], img_red, fila.reshape(gh, gw), f"bloque {capa}")
    fig.suptitle("Paso 2: ¿a qué parches mira cada consulta? (fila de A, promedio de las 6 cabezas)\n"
                 "Bloque 1: todas miran al MISMO parche (\"attention sink\"). "
                 "Luego: vecinos → todo el objeto o la región")
    plt.tight_layout()

    # Distancia media de atención por cabeza y por bloque
    yy, xx = np.divmod(np.arange(N), gw)
    pos = np.column_stack([xx, yy]) * P
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)   # (N, N) en píxeles
    dmedia = np.array([[(a[h, 1:, 1:] * dist).sum(1).mean() for h in range(a.shape[0])]
                       for a in att])                       # (12, 6)
    sumideros = {int(att[0][:, 1:, 1:].mean(0)[indice_token(x, y)].argmax()) for x, y in CONSULTAS.values()}
    print(f"        bloque 1: las {len(CONSULTAS)} consultas miran sobre todo al token "
          f"{sorted(sumideros)} -> 'attention sink' (un parche usado como depósito)")
    print("        distancia media de atención [px] por bloque (mín-máx entre cabezas):")
    for b, d in enumerate(dmedia, 1):
        print(f"          bloque {b:2d}: {d.min():6.1f} - {d.max():6.1f}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for h in range(dmedia.shape[1]):
        ax.scatter(np.arange(1, 13), dmedia[:, h], s=25, label=f"cabeza {h + 1}")
    ax.axhline(3 * P / 2, color="gray", ls="--", lw=1)
    ax.text(12.4, 3 * P / 2, "≈ conv 3x3", va="center", fontsize=8, color="gray")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("bloque del ViT")
    ax.set_ylabel("distancia media de atención [px]")
    ax.set_title("Paso 2: cuán lejos mira cada cabeza\n"
                 "(una CNN solo vería su vecindad; aquí hay cabezas globales desde el bloque 1)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    # -----------------------------------------------------------------------
    # PASO 3: representaciones de los bloques 3, 6, 9 y 12
    # -----------------------------------------------------------------------
    indices = cfg.out_indices                              # [3, 6, 9, 12]
    print(f"\nPASO 3  el decoder toma las salidas de los bloques {indices}")
    fig, axes = plt.subplots(1, len(indices), figsize=(16, 3.6))
    for ax, b in zip(axes, indices):
        tok = salida.hidden_states[b][0, 1:].numpy().T.reshape(-1, gh, gw)
        ax.imshow(pca_rgb(tok), interpolation="nearest")
        ax.set_title(f"salida del bloque {b}  ({gw}x{gh}x{tok.shape[0]})", fontsize=9)
        ax.axis("off")
    fig.suptitle("Paso 3: tokens tras la atención (PCA a RGB). Mismo color = representación "
                 "parecida: los parches se agrupan por objeto y por distancia")
    plt.tight_layout()

    # -----------------------------------------------------------------------
    # PASO 4: decoder DPT
    # -----------------------------------------------------------------------
    reas = [t[0].numpy() for t in capturas["reassemble"]]
    fus = [t[0].numpy() for t in capturas["fusion"]]
    print("\nPASO 4  decoder DPT")
    for b, r in zip(indices, reas):
        print(f"        reassemble (bloque {b:2d}): {r.shape[0]:3d} canales x {r.shape[1]}x{r.shape[2]}")
    for i, fz in enumerate(fus, 1):
        print(f"        fusión {i}: {fz.shape[0]:3d} canales x {fz.shape[1]}x{fz.shape[2]}")
    prof = salida.predicted_depth[0].numpy()
    print(f"        cabeza -> profundidad relativa {prof.shape[1]}x{prof.shape[0]}")

    fig, axes = plt.subplots(2, 5, figsize=(17, 6.5))
    for ax, b, r in zip(axes[0], indices, reas):
        ax.imshow(pca_rgb(r), interpolation="nearest")
        ax.set_title(f"reassemble bloque {b}\n{r.shape[0]} canales, {r.shape[2]}x{r.shape[1]}",
                     fontsize=9)
        ax.axis("off")
    axes[0, 4].axis("off")
    axes[0, 4].text(0, 0.5, "Reassemble:\nlos tokens vuelven a ser\nmapas 2D.\n\n"
                    "Bloques tempranos → más\nresolución (detalle).\n"
                    "Bloques tardíos → menos\nresolución (contexto).",
                    fontsize=10, va="center")
    for ax, i, fz in zip(axes[1], range(1, 5), fus):
        ax.imshow(pca_rgb(fz), interpolation="nearest")
        ax.set_title(f"fusión {i}: {fz.shape[2]}x{fz.shape[1]}", fontsize=9)
        ax.axis("off")
    axes[1, 4].imshow(prof, cmap="magma")
    axes[1, 4].set_title(f"cabeza → profundidad relativa\n{prof.shape[1]}x{prof.shape[0]} "
                         "(claro = cerca)", fontsize=9)
    axes[1, 4].axis("off")
    fig.suptitle("Paso 4: decoder DPT. Arriba: 4 escalas desde los tokens. "
                 "Abajo: fusión de grueso a fino → profundidad")
    plt.tight_layout()
    plt.show()
