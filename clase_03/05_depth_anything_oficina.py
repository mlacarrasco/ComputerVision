"""
Clase 03 - Depth Anything V2 con fotos propias (carpeta fotos)

Mismo método que 05_depth_anything_v2.py, pero con fotos reales de una
oficina tomadas con un celular, en vez de la imagen de muestra de Open3D.

  1. Profundidad métrica (en metros) de todas las fotos.
  2. Relativa vs. métrica en una foto: la relativa es ∝ 1/Z (cerca = alto)
     y no tiene unidades; la métrica entrega Z en metros.
  3. Nube de puntos 3D de una foto. La K se arma con la focal del EXIF:
        fx = fy = f_35mm · ancho / 36      (36 mm = ancho del sensor "full frame")
        cx, cy = centro de la imagen
     Es una aproximación: la focal equivalente de 35 mm se define por la diagonal.

     EN COLAB HACER
     !pip install -q pillow-heif open3d
    %run 09_depth_anything_oficina.py
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

try:
    import pillow_heif
    pillow_heif.register_heif_opener()        # Pillow aprende a abrir .HEIC
except ImportError:
    print("Aviso: sin pillow-heif no se pueden abrir fotos .HEIC  (pip install pillow-heif)")

# ---------------------------------------------------------------------------
# Parámetros (editar aquí)
# ---------------------------------------------------------------------------
# Carpeta junto al script. En Colab (código pegado en una celda) no existe
# __file__: entonces se busca "fotos" en la carpeta actual (/content).
try:
    AQUI = Path(__file__).resolve().parent
except NameError:
    AQUI = Path.cwd()
CARPETA = AQUI / "fotos"
ANCHO = 1024          # las fotos (5712 px) se reducen a este ancho para ir rápido
FOTO_3D = 2           # índice de la foto para la comparación y la nube 3D
MODELO_RELATIVO = "depth-anything/Depth-Anything-V2-Small-hf"
MODELO_METRICO = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

# Colab: en una celda o con %run aparece google.colab; con !python solo la variable de entorno
EN_COLAB = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


# ---------------------------------------------------------------------------
# 1) Leer las fotos y armar K desde el EXIF
# ---------------------------------------------------------------------------
def cargar_foto(ruta):
    img = Image.open(ruta)
    exif = img.getexif()
    f35 = exif.get_ifd(0x8769).get(0xA405)            # FocalLengthIn35mmFilm
    img = ImageOps.exif_transpose(img).convert("RGB")  # respeta la orientación
    escala = ANCHO / img.width
    img = img.resize((ANCHO, round(img.height * escala)), Image.LANCZOS)
    f35 = float(f35) if f35 else 26.0                  # valor típico si falta el dato
    f = f35 * img.width / 36.0
    K = np.array([[f, 0, img.width / 2],
                  [0, f, img.height / 2],
                  [0, 0, 1]])
    return img, K, f35


# ---------------------------------------------------------------------------
# 2) Depth Anything V2 (cada modelo se carga una sola vez)
# ---------------------------------------------------------------------------
_modelos = {}


@torch.no_grad()
def estimar_profundidad(rgb, nombre_modelo):
    if nombre_modelo not in _modelos:
        _modelos[nombre_modelo] = (AutoImageProcessor.from_pretrained(nombre_modelo),
                                   AutoModelForDepthEstimation.from_pretrained(nombre_modelo).to(device).eval())
    procesador, modelo = _modelos[nombre_modelo]
    entrada = procesador(images=rgb, return_tensors="pt").to(device)
    salida = modelo(**entrada)
    res = procesador.post_process_depth_estimation(salida, target_sizes=[(rgb.height, rgb.width)])
    return res[0]["predicted_depth"].cpu().numpy()


# ---------------------------------------------------------------------------
# 3) Retroproyección: Z + K -> puntos 3D   (X = (u - cx)·Z/fx, Y = (v - cy)·Z/fy)
# ---------------------------------------------------------------------------
def a_puntos(z, rgb, K, paso=3, z_max=8.0):
    h, w = z.shape
    u, v = np.meshgrid(np.arange(0, w, paso), np.arange(0, h, paso))
    Z = z[v, u]
    ok = (Z > 0) & (Z < z_max)
    X = (u - K[0, 2]) * Z / K[0, 0]
    Y = (v - K[1, 2]) * Z / K[1, 1]
    pts = np.column_stack([X[ok], Y[ok], Z[ok]])
    colores = np.asarray(rgb)[v, u][ok] / 255.0
    return pts, colores


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rutas = sorted(p for p in CARPETA.iterdir()
                   if p.suffix.lower() in (".heic", ".jpg", ".jpeg", ".png"))
    print(f"Dispositivo: {device}   ·   {len(rutas)} fotos en {CARPETA.name}/\n")

    fotos, profs = [], []
    print(f"{'Foto':<16}{'tamaño':>11}{'f35':>6}{'fx [px]':>9}{'Z mín':>8}{'Z mediana':>11}{'Z máx':>8}")
    for ruta in rutas:
        rgb, K, f35 = cargar_foto(ruta)
        z = estimar_profundidad(rgb, MODELO_METRICO)
        fotos.append((ruta.name, rgb, K))
        profs.append(z)
        print(f"{ruta.name:<16}{rgb.width:>5}x{rgb.height:<5}{f35:>6.0f}{K[0, 0]:>9.0f}"
              f"{z.min():>7.2f}m{np.median(z):>10.2f}m{z.max():>7.2f}m")

    # --- Figura 1: todas las fotos y su profundidad métrica (misma escala de color) ---
    vmin, vmax = np.percentile(np.concatenate([z.ravel() for z in profs]), [2, 98])
    n = len(fotos)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 4.6), layout="constrained", squeeze=False)
    for k, ((nombre, rgb, _), z) in enumerate(zip(fotos, profs)):
        axes[0, k].imshow(rgb); axes[0, k].set_title(f"{k}: {nombre}", fontsize=9)
        im = axes[1, k].imshow(z, cmap="turbo", vmin=vmin, vmax=vmax)
        axes[0, k].axis("off"); axes[1, k].axis("off")
    fig.colorbar(im, ax=axes[1, :], shrink=0.8, label="profundidad Z [m]")
    fig.suptitle("Depth Anything V2 (métrico, interiores): profundidad estimada desde UNA foto")

    # --- Figura 2: relativa vs. métrica en una foto ---
    nombre, rgb, K = fotos[FOTO_3D]
    z_met = profs[FOTO_3D]
    disp = estimar_profundidad(rgb, MODELO_RELATIVO)
    corr = np.corrcoef(disp.ravel(), 1.0 / z_met.ravel())[0, 1]
    print(f"\nFoto {FOTO_3D} ({nombre}): correlación entre la salida relativa y 1/Z métrica = {corr:.3f}")
    print("  -> la relativa se comporta como disparidad (1/Z): misma forma, sin unidades.")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    ax[0].imshow(rgb); ax[0].set_title(f"Entrada: {nombre}")
    fig.colorbar(ax[1].imshow(disp, cmap="magma"), ax=ax[1], shrink=0.85)
    ax[1].set_title("Relativa (∝ 1/Z, sin unidades): claro = cerca")
    fig.colorbar(ax[2].imshow(z_met, cmap="turbo", vmin=vmin, vmax=vmax), ax=ax[2], shrink=0.85, label="m")
    ax[2].set_title("Métrica: Z en metros (azul = cerca)")
    for a in ax:
        a.axis("off")

    # --- Vista 3D: nube de puntos desde UNA foto ---
    pts, colores = a_puntos(z_met, rgb, K)
    print(f"Nube 3D: {len(pts)} puntos   (fx = {K[0, 0]:.0f} px a {rgb.width} px de ancho)")
    titulo = f"Oficina en 3D desde una foto ({nombre})"
    if not EN_COLAB:
        plt.show()   # cerrar las figuras para abrir la vista 3D
        nube = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts * [1, -1, -1]))  # Y arriba, Z hacia la pantalla
        nube.colors = o3d.utility.Vector3dVector(colores)
        o3d.visualization.draw_geometries([nube, o3d.geometry.TriangleMesh.create_coordinate_frame(0.3)],
                                          window_name=titulo, width=1200, height=750)
    else:
        # Colab: vista 3D interactiva con Plotly (rotar: arrastrar · zoom: rueda · mover: clic derecho)
        import plotly.graph_objects as go
        plt.show()
        sel = np.random.default_rng(0).choice(len(pts), min(60000, len(pts)), replace=False)
        p, c = pts[sel], (colores[sel] * 255).astype(int)
        fig3d = go.Figure(go.Scatter3d(
            x=p[:, 0], y=p[:, 2], z=-p[:, 1],                  # Plotly usa Z hacia arriba: (X, Z, -Y)
            mode="markers",
            marker=dict(size=2, color=[f"rgb({r},{g},{b})" for r, g, b in c]),
            hoverinfo="skip"))
        sin_ejes = dict(visible=False)
        fig3d.update_layout(
            title=dict(text=titulo, font=dict(color="white")),
            paper_bgcolor="black", height=700, margin=dict(l=0, r=0, t=40, b=0),
            scene=dict(xaxis=sin_ejes, yaxis=sin_ejes, zaxis=sin_ejes, bgcolor="black",
                       aspectmode="data",
                       camera=dict(eye=dict(x=-0.35, y=-1.25, z=0.15), up=dict(x=0, y=0, z=1))))
        fig3d.write_html("nube_3d.html", include_plotlyjs="cdn")   # copia para abrir en el navegador
        if "google.colab" in sys.modules:       # celda o %run: se dibuja en el notebook
            fig3d.show()
        else:                                   # !python: otro proceso, no puede dibujar en el notebook
            print("\n*** Ejecutado con !python: Colab no puede mostrar figuras así. ***")
            print("*** Usa  %run 09_depth_anything_oficina.py  o descarga nube_3d.html ***")
