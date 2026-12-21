"""
CHMv2: altura de los árboles desde una imagen satelital (Meta, 2026).

CHMv2 (Canopy Height Maps v2) es "Depth Anything mirando hacia abajo":
    imagen satelital RGB (~0.5 m/píxel)  ->  altura del dosel en METROS por píxel

Arquitectura (la misma familia que vimos con Depth Anything V2 en la clase 3):
    DINOv3 ViT-L (congelado, preentrenado en millones de imágenes satelitales)
      -> features de 4 capas (6, 12, 18, 24)
      -> cabeza DPT (reensambla los tokens en mapas a distintas escalas)
      -> 256 "bins" de altura; la salida es el promedio ponderado de los bins
         (clasificación suave en vez de regresión directa)

Diferencia clave con Depth Anything:
    - Depth Anything: distancia a la CÁMARA (relativa o métrica).
    - CHMv2: altura sobre el SUELO. La cámara está a ~600 km, así que la
      "profundidad" de cada píxel es casi igual; lo que importa es cuánto
      sobresale cada objeto -> métrica en metros sin ambigüedad de escala.
    - Se entrenó con alturas de LiDAR aéreo como verdad de terreno.

Para discutir en clase: la escena por defecto (Cerro Santa Lucía) mezcla
árboles con edificios. ¿Qué altura les asigna el modelo a los edificios?
¿Mide "árboles" o "cualquier cosa que sobresale"?

Imagen: mosaicos de Esri World Imagery (en gran parte Maxar, igual que el
entrenamiento de CHMv2). Fuente: Esri, Maxar, Earthstar Geographics.

ACCESO AL MODELO (una vez):
  1. Entrar a https://huggingface.co/facebook/dinov3-vitl16-chmv2-dpt-head
     y aceptar la licencia DINOv3 (el formulario de Meta).
  2. En la terminal:  hf auth login   (pegar un token de lectura)
  El modelo (~1.3 GB) se descarga solo la primera vez.

Ejecutar:  python clase_05/chmv2_altura_arboles.py
"""

import io
import math
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from PIL import Image
from transformers import CHMv2ForDepthEstimation, CHMv2ImageProcessor

# ----------------------------------------------------------------------------
# Parámetros (editar aquí)
# ----------------------------------------------------------------------------
LAT, LON = -33.4405, -70.6440   # Cerro Santa Lucía, Santiago. Prueba otro lugar.
ZOOM = 18                       # zoom 18 ≈ 0.5 m/píxel (resolución de entrenamiento)
TILES = 3                       # mosaico de 3x3 tiles de 256 px -> 768x768 px
MODELO = "facebook/dinov3-vitl16-chmv2-dpt-head"
UMBRAL_ARBOL = 3.0              # altura mínima [m] para contar como dosel

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"


def descargar_satelital(lat, lon, zoom, n):
    """Descarga n x n tiles de Esri World Imagery centrados en (lat, lon)."""
    m = 2 ** zoom
    x0 = int((lon + 180) / 360 * m) - n // 2
    y0 = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * m) - n // 2
    url = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    mosaico = Image.new("RGB", (256 * n, 256 * n))
    for i in range(n):
        for j in range(n):
            req = urllib.request.Request(url.format(z=zoom, y=y0 + i, x=x0 + j),
                                         headers={"User-Agent": "python-urllib"})
            tile = Image.open(io.BytesIO(urllib.request.urlopen(req).read())).convert("RGB")
            mosaico.paste(tile, (256 * j, 256 * i))
    gsd = 156543.03 * math.cos(math.radians(lat)) / m   # metros por píxel (Web Mercator)
    return mosaico, gsd


# ----------------------------------------------------------------------------
# 0. Imagen satelital
# ----------------------------------------------------------------------------
imagen, gsd = descargar_satelital(LAT, LON, ZOOM, TILES)
rgb = np.asarray(imagen)
h, w = rgb.shape[:2]
print(f"Imagen: {w}x{h} px,  {gsd:.2f} m/píxel  ->  {w * gsd:.0f} x {h * gsd:.0f} m")

# ----------------------------------------------------------------------------
# 1. CHMv2: altura por píxel
# ----------------------------------------------------------------------------
procesador = CHMv2ImageProcessor.from_pretrained(MODELO)
modelo = CHMv2ForDepthEstimation.from_pretrained(MODELO).to(device).eval()

entradas = procesador(images=imagen, return_tensors="pt").to(device)
print("Tensor de entrada:", tuple(entradas["pixel_values"].shape),
      f"-> {entradas['pixel_values'].shape[-1] // 16}x{entradas['pixel_values'].shape[-2] // 16}"
      " tokens de 16x16 para el ViT")
with torch.no_grad():
    salida = modelo(**entradas)
altura = procesador.post_process_depth_estimation(salida, target_sizes=[(h, w)])[0]
altura = altura["predicted_depth"].cpu().numpy()          # metros

# ----------------------------------------------------------------------------
# 2. Números: cobertura y alturas
# ----------------------------------------------------------------------------
dosel = altura > UMBRAL_ARBOL
area_px = gsd ** 2
print(f"\nAltura máxima: {altura.max():.1f} m    percentil 95: {np.percentile(altura, 95):.1f} m")
print(f"Cobertura de dosel (> {UMBRAL_ARBOL:.0f} m): {100 * dosel.mean():.1f} %"
      f"  =  {dosel.sum() * area_px / 1e4:.2f} ha de {h * w * area_px / 1e4:.2f} ha")
if dosel.any():
    print(f"Altura media del dosel: {altura[dosel].mean():.1f} m")

# ----------------------------------------------------------------------------
# 3. Figuras
# ----------------------------------------------------------------------------
ext = [0, w * gsd, h * gsd, 0]      # ejes en metros
fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
ax[0].imshow(rgb, extent=ext)
ax[0].set_title("Imagen satelital (Esri, Maxar)")
im = ax[1].imshow(altura, cmap="viridis", extent=ext, vmin=0)
ax[1].set_title("CHMv2: altura del dosel")
plt.colorbar(im, ax=ax[1], fraction=0.046, label="altura [m]")
ax[2].imshow(rgb, extent=ext)
ax[2].imshow(np.where(dosel, altura, np.nan), cmap="YlGn", extent=ext, alpha=0.7, vmin=0)
ax[2].set_title(f"Dosel > {UMBRAL_ARBOL:.0f} m: {100 * dosel.mean():.0f} % del área")
for a in ax:
    a.set_xlabel("x [m]")
ax[0].set_ylabel("y [m]")
plt.tight_layout()

# Perfil de alturas a lo largo de la fila central
fila = h // 2
fig, ax = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [2, 1]})
ax[0].imshow(rgb, extent=ext)
ax[0].axhline(fila * gsd, color="yellow", lw=2)
ax[0].set_title("Perfil a lo largo de la línea amarilla")
x_m = np.arange(w) * gsd
ax[1].fill_between(x_m, altura[fila], color="forestgreen", alpha=0.6)
ax[1].axhline(UMBRAL_ARBOL, color="gray", ls="--", lw=1, label=f"umbral {UMBRAL_ARBOL:.0f} m")
ax[1].set_xlim(0, w * gsd)
ax[1].set_xlabel("x [m]"); ax[1].set_ylabel("altura [m]")
ax[1].legend(loc="upper right")
plt.tight_layout()

# ----------------------------------------------------------------------------
# 4. Open3D: la imagen "levantada" con la altura estimada
#    cada píxel -> punto (x, y, altura), en metros reales en los 3 ejes
# ----------------------------------------------------------------------------
v, u = np.mgrid[0:h, 0:w]
P = np.column_stack([u.ravel() * gsd, -v.ravel() * gsd, altura.ravel()])
nube = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
nube.colors = o3d.utility.Vector3dVector(rgb.reshape(-1, 3) / 255.0)
ejes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=20)   # ejes de 20 m

plt.show()   # cerrar las figuras para abrir la vista 3D
o3d.visualization.draw_geometries([nube, ejes], window_name="CHMv2: alturas en 3D",
                                  width=1280, height=800)
