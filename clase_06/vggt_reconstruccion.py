"""
VGGT: cámaras, profundidad, nube 3D y tracks de N imágenes en UNA pasada.

Evolución de la clase:
  Clase 3  F clásica:  SIFT -> RANSAC -> F -> E (K conocida) -> R,t -> triangular   (2 vistas)
  Clase 5  DUSt3R:     red por PARES -> pointmaps -> alineamiento global (optimiza)  (N vistas)
  Clase 5  VGGT:       red con TODAS las vistas a la vez -> todo directo, sin optimizar

VGGT (Visual Geometry Grounded Transformer, Wang et al., CVPR 2025, Meta + Oxford):
  entrada:  S imágenes (S = 1 ... cientos)
  salida:   - cámara de cada imagen (extrínseca R|t e intrínseca K)
            - mapa de profundidad + confianza por imagen
            - pointmap (X, Y, Z por píxel) en el sistema de la cámara 1
            - tracks: dónde aparece un punto de la imagen 1 en todas las demás

Arquitectura (~1.200 M parámetros):
  cada imagen -> parches 14x14 con DINOv2 -> tokens
  + 1 token de "cámara" por imagen
  24 bloques que ALTERNAN:
     atención por frame  (cada imagen mira solo sus tokens)
     atención global     (todos los tokens de todas las imágenes se miran)
  -> cabeza de cámara (lee el token de cámara)
  -> cabezas DPT para profundidad, pointmap y tracking

La atención global es la generalización del cross-attention de LightGlue
(clase 4) y DUSt3R: en vez de 2 imágenes, S imágenes conversan a la vez.

Datos (elegir con FUENTE):
  "sala"     -> todas las fotos de la carpeta clase_05/sala (sin poses reales)
  "fountain" -> fotos "Fountain" (Kinect) como en fundamental_open3d.py y
                dust3r_reconstruccion.py, con poses reales para comparar.

Instalación (una vez):
    cd clase_05 && git clone https://github.com/facebookresearch/vggt
    pip install einops safetensors
El modelo (~5 GB) se descarga solo la primera vez.
Licencia del modelo VGGT-1B: CC BY-NC 4.0 (uso académico, no comercial).

Ejecutar:  python clase_05/vggt_reconstruccion.py
"""

import glob
import os
import sys
import tempfile
import time

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from PIL import Image, ImageOps

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "vggt"))
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

# ----------------------------------------------------------------------------
# Parámetros (editar aquí)
# ----------------------------------------------------------------------------
FUENTE = "sala"              # "sala" (fotos propias) o "fountain" (Open3D, con poses reales)
CARPETA = os.path.join(AQUI, "sala")   # se usan todas las fotos, en orden alfabético
VISTAS = [12, 14, 16, 18, 20, 22]   # sólo para "fountain": fotos 0..32; la 1ª es la referencia
LADO_MAX = 1024              # las fotos de la carpeta se reducen a este lado máximo
MODELO = "facebook/VGGT-1B"
PERCENTIL_CONF = 30          # se descarta el 30 % de píxeles con menor confianza
N_TRACKS = 24                # puntos de la imagen 1 a seguir en todas las vistas

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"


def leer_poses(ruta):
    """key.log: por cada foto, 1 línea de índices + matriz 4x4 cámara -> mundo."""
    v = open(ruta).read().split()
    return [np.array(v[k + 3:k + 19], float).reshape(4, 4) for k in range(0, len(v), 19)]


def angulo(R):
    """Ángulo (grados) de una matriz de rotación."""
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def angulo_vectores(a, b):
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def preparar_fotos(rutas, lado_max=LADO_MAX):
    """Endereza según EXIF (fotos de celular), pasa a RGB y reduce el tamaño.
    El cargador de VGGT no aplica la orientación EXIF: sin esto una foto
    tomada con el celular girado llega de lado o de cabeza a la red."""
    tmp = tempfile.mkdtemp(prefix="vggt_")
    salida = []
    for r in rutas:
        img = ImageOps.exif_transpose(Image.open(r)).convert("RGB")
        img.thumbnail((lado_max, lado_max))
        nueva = os.path.join(tmp, os.path.splitext(os.path.basename(r))[0] + ".png")
        img.save(nueva)
        salida.append(nueva)
    return salida


def a_4x4(extr):
    """[R|t] (3x4) -> 4x4."""
    T = np.eye(4)
    T[:3, :] = extr
    return T


# ----------------------------------------------------------------------------
# 0. Imágenes
# ----------------------------------------------------------------------------
if FUENTE == "sala":
    rutas = sorted(r for r in glob.glob(os.path.join(CARPETA, "*"))
                   if r.lower().endswith((".jpg", ".jpeg", ".png")))
    if not rutas:
        sys.exit(f"No hay imágenes .jpg/.png en {CARPETA}")
    nombres = [os.path.splitext(os.path.basename(r))[0] for r in rutas]
    rutas = preparar_fotos(rutas)
else:
    datos = o3d.data.SampleFountainRGBDImages()
    rutas = [datos.color_paths[i] for i in VISTAS]
    nombres = [str(i) for i in VISTAS]
imagenes = load_and_preprocess_images(rutas).to(device)     # (S, 3, H, W) en [0, 1]
S, _, H, W = imagenes.shape
print(f"{S} vistas {nombres}, redimensionadas a {W}x{H}   (dispositivo: {device})")
print(f"Tokens: {S} imágenes x {(H // 14) * (W // 14)} parches de 14x14"
      f" = {S * (H // 14) * (W // 14)} tokens en la atención global")

# ----------------------------------------------------------------------------
# 1. Una sola pasada por la red (con los puntos a seguir)
# ----------------------------------------------------------------------------
modelo = VGGT.from_pretrained(MODELO).to(device).eval()

# Puntos a seguir: una grilla sobre la imagen 1 (en píxeles de la imagen 518 px)
gy, gx = np.mgrid[0.15:0.85:4j, 0.1:0.9:6j]
consultas = torch.tensor(np.column_stack([gx.ravel() * W, gy.ravel() * H])[:N_TRACKS],
                         dtype=torch.float32, device=device)

t0 = time.time()
with torch.no_grad():
    pred = modelo(imagenes, query_points=consultas)
if device == "mps":
    torch.mps.synchronize()
print(f"Inferencia: {time.time() - t0:.1f} s para {S} imágenes (sin optimización posterior)")

extr, intr = pose_encoding_to_extri_intri(pred["pose_enc"], (H, W))   # cámara <- mundo
extr = extr[0].cpu().numpy()            # (S, 3, 4)
intr = intr[0].cpu().numpy()            # (S, 3, 3)
prof = pred["depth"][0].cpu().numpy()   # (S, H, W, 1)
conf = pred["depth_conf"][0].cpu().numpy()
tracks = pred["track"][0].cpu().numpy()  # (S, N, 2) en píxeles
visible = pred["vis"][0].cpu().numpy()   # (S, N)

# Nube 3D: profundidad + cámaras (más precisa que la cabeza de pointmap)
pts3d = unproject_depth_map_to_point_map(prof, extr, intr)   # (S, H, W, 3)
mascara = conf > np.percentile(conf, PERCENTIL_CONF)

# ----------------------------------------------------------------------------
# 2. Cámaras estimadas (y, con "fountain", comparación con la verdad)
#    VGGT pone el mundo en la cámara 1 -> la pose de la vista k respecto de la 1
#    es directamente su extrínseca.
# ----------------------------------------------------------------------------
if FUENTE == "fountain":
    T_real = leer_poses(datos.keyframe_poses_log_path)
    fx_real = 525.0 * W / 640
    print(f"\nFocal real (fx): {fx_real:.0f} px   (VGGT no la recibe: la estima)")
    print(" vista   focal est.   rot. real   rot. est.   error rot.   error dir. t")
    for k in range(S):
        rel_real = np.linalg.inv(T_real[VISTAS[0]]) @ T_real[VISTAS[k]]   # cám. k -> cám. 1
        rel_est = np.linalg.inv(a_4x4(extr[k]))                            # cám. k -> mundo = cám. 1
        err_r = angulo(rel_est[:3, :3].T @ rel_real[:3, :3])
        err_t = angulo_vectores(rel_est[:3, 3], rel_real[:3, 3]) if k else 0.0
        print(f"  {nombres[k]:>3}    {intr[k, 0, 0]:7.0f} px   {angulo(rel_real[:3, :3]):7.1f}°"
              f"    {angulo(rel_est[:3, :3]):7.1f}°    {err_r:7.1f}°     {err_t:7.1f}°")
else:
    print("\n(sin poses reales: sólo lo que estima VGGT)")
    print(" vista   focal est.   rot. respecto de la vista 1")
    for k in range(S):
        rel_est = np.linalg.inv(a_4x4(extr[k]))
        print(f"  {nombres[k]:>3}    {intr[k, 0, 0]:7.0f} px   {angulo(rel_est[:3, :3]):7.1f}°")

# ----------------------------------------------------------------------------
# 3. Figura: imágenes, profundidad y confianza de cada vista
# ----------------------------------------------------------------------------
rgb = imagenes.permute(0, 2, 3, 1).cpu().numpy()
fig, ax = plt.subplots(3, S, figsize=(2.2 * S, 5.6), squeeze=False)
for k in range(S):
    ax[0, k].imshow(rgb[k])
    ax[0, k].set_title(f"foto {nombres[k]}", fontsize=9)
    ax[1, k].imshow(np.where(mascara[k], prof[k, ..., 0], np.nan), cmap="turbo")
    ax[2, k].imshow(conf[k], cmap="viridis")
ax[0, 0].set_ylabel("imagen"); ax[1, 0].set_ylabel("profundidad"); ax[2, 0].set_ylabel("confianza")
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
fig.suptitle(f"VGGT: {S} imágenes procesadas juntas en una pasada")
plt.tight_layout()

# ----------------------------------------------------------------------------
# 4. Figura: tracks. Cada color es un mismo punto físico a través de las vistas
# ----------------------------------------------------------------------------
colores = plt.cm.tab20(np.linspace(0, 1, len(consultas)))
fig, ax = plt.subplots(2, (S + 1) // 2, figsize=(3.2 * ((S + 1) // 2), 5.6), squeeze=False)
for k, a in enumerate(ax.ravel()):
    a.axis("off")
    if k >= S:
        continue
    a.imshow(rgb[k])
    vis = visible[k] > 0.5
    a.scatter(tracks[k, vis, 0], tracks[k, vis, 1], c=colores[vis], s=25,
              edgecolors="white", linewidths=0.8)
    a.set_title(f"foto {nombres[k]}: {vis.sum()}/{len(vis)} visibles", fontsize=9)
fig.suptitle("Tracking: puntos de la primera imagen encontrados en todas las demás")
plt.tight_layout()

# ----------------------------------------------------------------------------
# 5. Open3D: nube de todas las vistas + cámaras estimadas
# ----------------------------------------------------------------------------
P = pts3d[mascara]
C = rgb[mascara]
nube = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
nube.colors = o3d.utility.Vector3dVector(C)
print(f"\nNube final: {len(P)} puntos")

geoms = [nube]
escala = 0.15 * np.median(np.linalg.norm(P, axis=1))
colores_cam = plt.cm.autumn(np.linspace(0, 1, S))[:, :3]
for k in range(S):
    cam = o3d.geometry.LineSet.create_camera_visualization(
        W, H, intr[k].astype(np.float64), a_4x4(extr[k]), escala)   # recibe mundo -> cámara
    cam.paint_uniform_color(colores_cam[k])
    geoms.append(cam)

plt.show()   # cerrar las figuras para abrir la vista 3D
o3d.visualization.draw_geometries(geoms, window_name="VGGT: nube + cámaras estimadas",
                                  width=1280, height=800)
