"""
DUSt3R: reconstrucción 3D a partir de imágenes, sin calibración y sin matching.

Clase 3 (fundamental_open3d.py) hizo el camino clásico:
    SIFT -> matching -> RANSAC -> F -> E = KᵀFK (K conocida) -> R, t -> triangulación

DUSt3R (Wang et al., CVPR 2024) cambia todo eso por UNA red (Transformer):
    par de imágenes (I1, I2)  ->  dos "pointmaps" X1, X2  (H x W x 3)
    X1[v, u] = punto 3D que ve el píxel (u, v) de I1
    X2[v, u] = punto 3D que ve el píxel (u, v) de I2
    ¡ambos expresados en el sistema de coordenadas de la cámara 1!
  + un mapa de confianza por píxel.

Arquitectura: encoder ViT compartido (parches 16x16 -> tokens), luego dos
decoders que se miran con cross-attention (como LightGlue, clase 4) y una
cabeza DPT que regresa (x, y, z) por píxel.

De los pointmaps sale todo lo demás:
  - profundidad  = componente Z de X1
  - focal        = la f que mejor explica u ≈ f·X/Z + cx
  - pose         = alineando X2 con su propia vista
  - matching     = vecinos más cercanos recíprocos EN 3D (no en descriptores)
Con más de 2 imágenes, un "alineamiento global" junta todos los pares en
un mismo sistema de coordenadas.

Datos (elegir con FUENTE):
  "sala"     -> todas las fotos de la carpeta clase_05/sala (sin poses reales)
  "fountain" -> mismas fotos "Fountain" (Kinect) de la clase 3, con poses y
                profundidad reales para comparar.

Instalación (una vez):
    cd clase_05 && git clone --recursive https://github.com/naver/dust3r
    pip install roma einops trimesh scipy torchvision
El modelo (~2 GB) se descarga solo la primera vez.
Licencia del modelo: CC BY-NC-SA 4.0 (uso académico, no comercial).

Ejecutar:  python clase_05/dust3r_reconstruccion.py
"""

import glob
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "dust3r"))
from dust3r.cloud_opt import GlobalAlignerMode, global_aligner  # noqa: E402
from dust3r.image_pairs import make_pairs  # noqa: E402
from dust3r.inference import inference  # noqa: E402
from dust3r.model import AsymmetricCroCo3DStereo  # noqa: E402
from dust3r.utils.geometry import find_reciprocal_matches  # noqa: E402
from dust3r.utils.image import load_images  # noqa: E402

# ----------------------------------------------------------------------------
# Parámetros (editar aquí)
# ----------------------------------------------------------------------------
FUENTE = "sala"             # "sala" (fotos propias) o "fountain" (Open3D, con poses reales)
CARPETA = os.path.join(AQUI, "sala")   # se usan todas las fotos, en orden alfabético
VISTAS = [12, 14, 16, 18]   # sólo para "fountain": fotos 0..32. Prueba [12, 18].
MODELO = "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"
TAM = 512                   # DUSt3R trabaja con el lado mayor = 512 px
UMBRAL_CONF = 3.0           # píxeles con confianza menor se descartan
F_REAL = 525.0 * TAM / 640  # focal real del Kinect, escalada a 512 px de ancho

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


def a_color(P, msk):
    """Pointmap (H, W, 3) -> imagen RGB: cada coordenada X, Y, Z normalizada a [0, 1]."""
    lo, hi = np.percentile(P[msk], 2, axis=0), np.percentile(P[msk], 98, axis=0)
    return np.clip((P - lo) / (hi - lo), 0, 1)


# ----------------------------------------------------------------------------
# 0. Imágenes
# ----------------------------------------------------------------------------
if FUENTE == "sala":
    rutas = sorted(r for r in glob.glob(os.path.join(CARPETA, "*"))
                   if r.lower().endswith((".jpg", ".jpeg", ".png")))
    if not rutas:
        sys.exit(f"No hay imágenes .jpg/.png en {CARPETA}")
    nombres = [os.path.splitext(os.path.basename(r))[0] for r in rutas]
else:
    datos = o3d.data.SampleFountainRGBDImages()
    rutas = [datos.color_paths[i] for i in VISTAS]
    nombres = [str(i) for i in VISTAS]
# load_images ya endereza según EXIF (fotos de celular) y deja el lado mayor en 512 px
imagenes = load_images(rutas, size=TAM, verbose=False)
tamanos = [tuple(int(x) for x in im["true_shape"][0]) for im in imagenes]   # (H, W) de cada vista
H, W = tamanos[0]
print(f"{len(rutas)} vistas {nombres}, redimensionadas a {sorted(set(tamanos))} (H, W)"
      f"   (dispositivo: {device})")

# ----------------------------------------------------------------------------
# 1. Red: un pointmap por imagen y por par
# ----------------------------------------------------------------------------
modelo = AsymmetricCroCo3DStereo.from_pretrained(MODELO).to(device)
pares = make_pairs(imagenes, scene_graph="complete", symmetrize=True)  # (i,j) y (j,i)
salida = inference(pares, modelo, device, batch_size=1, verbose=False)
print(f"Pares procesados por la red: {len(pares)}")

# ----------------------------------------------------------------------------
# 2. Alineamiento global: todas las vistas en un mismo sistema de coordenadas
#    (con 2 vistas es casi inmediato; con N vistas optimiza poses + escalas)
# ----------------------------------------------------------------------------
escena = global_aligner(salida, device=device, mode=GlobalAlignerMode.PointCloudOptimizer,
                        verbose=False)
escena.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=0.01)
escena.min_conf_thr = float(escena.conf_trf(torch.tensor(UMBRAL_CONF)))

imgs = escena.imgs                                              # RGB en [0, 1]
pts3d = [p.detach().cpu().numpy() for p in escena.get_pts3d()]  # (H, W, 3) en el mundo
conf = [c.detach().cpu().numpy() for c in escena.im_conf]       # (H, W)
mascara = [m.detach().cpu().numpy() for m in escena.get_masks()]
focales = escena.get_focals().detach().cpu().numpy().ravel()
poses = escena.get_im_poses().detach().cpu().numpy()            # cámara -> mundo
prof = [d.detach().cpu().numpy() for d in escena.get_depthmaps()]

# ----------------------------------------------------------------------------
# 3. Cámaras estimadas (y, con "fountain", comparación con la verdad:
#    el dataset trae poses y profundidad del Kinect)
# ----------------------------------------------------------------------------
if FUENTE == "fountain":
    T_real = leer_poses(datos.keyframe_poses_log_path)
    print(f"\nFocal real: {F_REAL:.0f} px   (DUSt3R no la recibe: la estima)")
    print(" vista   focal est.   rot. real   rot. est.   error rot.   error dir. t")
    for k in range(len(VISTAS)):
        # pose de la vista k respecto de la vista 0
        rel_real = np.linalg.inv(T_real[VISTAS[0]]) @ T_real[VISTAS[k]]
        rel_est = np.linalg.inv(poses[0]) @ poses[k]
        err_r = angulo(rel_est[:3, :3].T @ rel_real[:3, :3])
        err_t = angulo_vectores(rel_est[:3, 3], rel_real[:3, 3]) if k else 0.0
        print(f"  {nombres[k]:>3}    {focales[k]:7.0f} px   {angulo(rel_real[:3, :3]):7.1f}°"
              f"    {angulo(rel_est[:3, :3]):7.1f}°    {err_r:7.1f}°     {err_t:7.1f}°")

    # Profundidad: DUSt3R no conoce la escala -> se ajusta un factor y se mide AbsRel
    z_real = cv2.imread(datos.depth_paths[VISTAS[0]], cv2.IMREAD_UNCHANGED) / 1000.0  # mm -> m
    z_real = cv2.resize(z_real, (W, H), interpolation=cv2.INTER_NEAREST)
    v = (z_real > 0) & mascara[0]
    s = np.median(z_real[v] / prof[0][v])
    absrel = np.mean(np.abs(s * prof[0][v] - z_real[v]) / z_real[v])
    print(f"\nProfundidad vista {nombres[0]} vs Kinect (tras ajustar escala x{s:.2f}):"
          f" AbsRel = {absrel:.3f}")
else:
    print("\n(sin poses reales: sólo lo que estima DUSt3R)")
    print(" vista   focal est.   rot. respecto de la vista 1")
    for k in range(len(rutas)):
        rel_est = np.linalg.inv(poses[0]) @ poses[k]
        print(f"  {nombres[k]:>3}    {focales[k]:7.0f} px   {angulo(rel_est[:3, :3]):7.1f}°")

# ----------------------------------------------------------------------------
# 4. Figura: imagen | pointmap (X,Y,Z como RGB) | profundidad | confianza
# ----------------------------------------------------------------------------
n = len(rutas)
fig, ax = plt.subplots(n, 4, figsize=(14, 2.6 * n), squeeze=False)
for k in range(n):
    ax[k, 0].imshow(imgs[k])
    ax[k, 1].imshow(a_color(pts3d[k], mascara[k]))
    ax[k, 2].imshow(np.where(mascara[k], prof[k], np.nan), cmap="turbo")
    im = ax[k, 3].imshow(conf[k], cmap="viridis")
    ax[k, 0].set_ylabel(f"foto {nombres[k]}")
    plt.colorbar(im, ax=ax[k, 3], fraction=0.035)
for j, t in enumerate(["Imagen", "Pointmap (X,Y,Z → R,G,B)", "Profundidad Z", "Confianza"]):
    ax[0, j].set_title(t)
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("Salida de DUSt3R: un punto 3D por píxel, en un sistema común")
plt.tight_layout()

# ----------------------------------------------------------------------------
# 5. Matching gratis: vecinos más cercanos recíprocos en 3D (primera vs última)
# ----------------------------------------------------------------------------
a, b = 0, n - 1
yx_a = np.argwhere(mascara[a]); yx_b = np.argwhere(mascara[b])
P_a = pts3d[a][mascara[a]]; P_b = pts3d[b][mascara[b]]
recip, nn_b_en_a, n_match = find_reciprocal_matches(P_a, P_b)
m_b = yx_b[recip][:, ::-1]                 # (u, v) en la imagen b
m_a = yx_a[nn_b_en_a[recip]][:, ::-1]      # su pareja en la imagen a
print(f"Correspondencias recíprocas 3D entre fotos {nombres[a]} y {nombres[b]}: {n_match}")

rng = np.random.default_rng(0)
sel = rng.choice(n_match, size=min(60, n_match), replace=False)
# las dos fotos pueden tener distinto alto (p. ej. 4:3 y 16:9): se rellena con blanco
alto = max(imgs[a].shape[0], imgs[b].shape[0])
lienzo = np.hstack([np.pad(im, ((0, alto - im.shape[0]), (0, 0), (0, 0)), constant_values=1)
                    for im in (imgs[a], imgs[b])])
Wa = imgs[a].shape[1]
fig, axm = plt.subplots(figsize=(12, 5))
axm.imshow(lienzo)
for (ua, va), (ub, vb) in zip(m_a[sel], m_b[sel]):
    axm.plot([ua, ub + Wa], [va, vb], "-o", lw=1, ms=3)
axm.set_title(f"Correspondencias sin SIFT ni descriptores: {n_match} (se muestran {len(sel)})")
axm.axis("off")
plt.tight_layout()

# ----------------------------------------------------------------------------
# 6. Open3D: nube de todas las vistas + cámaras estimadas
# ----------------------------------------------------------------------------
P = np.concatenate([pts3d[k][mascara[k]] for k in range(n)])
C = np.concatenate([imgs[k][mascara[k]] for k in range(n)])
nube = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
nube.colors = o3d.utility.Vector3dVector(C)
print(f"Nube final: {len(P)} puntos")

geoms = [nube]
escala = 0.15 * np.median(np.linalg.norm(P - poses[0][:3, 3], axis=1))
colores_cam = plt.cm.autumn(np.linspace(0, 1, n))[:, :3]
for k in range(n):
    Hk, Wk = tamanos[k]
    K = np.array([[focales[k], 0, Wk / 2], [0, focales[k], Hk / 2], [0, 0, 1]])
    cam = o3d.geometry.LineSet.create_camera_visualization(
        Wk, Hk, K, np.linalg.inv(poses[k]), escala)   # recibe mundo -> cámara
    cam.paint_uniform_color(colores_cam[k])
    geoms.append(cam)

plt.show()   # cerrar las figuras para abrir la vista 3D
o3d.visualization.draw_geometries(geoms, window_name="DUSt3R: nube + cámaras estimadas",
                                  width=1280, height=800)
