"""
MASt3R: DUSt3R + descriptores para matching + escala MÉTRICA.

MASt3R (Leroy, Cabon, Revaud, ECCV 2024, Naver Labs) parte de DUSt3R y le agrega
una tercera cabeza:

    par (I1, I2) -> encoder ViT + decoders con cross-attention ->
        cabeza 1: pointmap X1  (H x W x 3)      como DUSt3R
        cabeza 2: pointmap X2  (H x W x 3)      como DUSt3R
        cabeza 3: descriptor D (H x W x 24)     NUEVO: un descriptor por píxel

¿Por qué otra cabeza si DUSt3R ya daba correspondencias (vecinos en 3D)?
    Los pointmaps son suaves y algo imprecisos -> matches "aproximados".
    Los descriptores se entrenan para distinguir píxeles (como SIFT, pero
    aprendidos y mirando AMBAS imágenes gracias al cross-attention).
    Se emparejan con vecinos más cercanos recíprocos (rápido, sin test de razón).

Además, MASt3R se entrenó con escala MÉTRICA: X1 está en metros.
DUSt3R y Depth Anything relativo necesitaban ajustar un factor de escala;
MASt3R no (en el caso ideal).

Este script:
  A) Fountain (fotos 12 y 18, como en clase 3 y en dust3r/vggt):
       matches, F, pose con PnP en metros y profundidad métrica vs Kinect.
  B) El caso "difícil" de la clase 4 (elon.webp rotada 60°, escala 0.5):
       SuperPoint+LightGlue obtuvo 0 matches. ¿Y MASt3R?

Instalación (una vez):
    cd clase_05 && git clone --recursive https://github.com/naver/mast3r
    pip install roma einops trimesh scipy scikit-learn torchvision
El modelo (~2.7 GB) se descarga solo la primera vez.
Licencia: CC BY-NC-SA 4.0 (uso académico, no comercial).

Ejecutar:  python clase_05/mast3r_matching.py
"""

import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "mast3r"))
sys.path.insert(0, os.path.join(AQUI, "..", "clase_04"))
import mast3r.utils.path_to_dust3r  # noqa: E402,F401  (agrega dust3r al path)
from dust3r.inference import inference  # noqa: E402
from dust3r.post_process import estimate_focal_knowing_depth  # noqa: E402
from dust3r.utils.image import ImgNorm  # noqa: E402
from mast3r.fast_nn import fast_reciprocal_NNs  # noqa: E402
from mast3r.model import AsymmetricMASt3R  # noqa: E402
import importlib  # noqa: E402
crear_par = importlib.import_module("02_rootsift_matching").crear_par   # clase 4

# ----------------------------------------------------------------------------
# Parámetros (editar aquí)
# ----------------------------------------------------------------------------
I1, I2 = 12, 18               # fotos del dataset Fountain
MODELO = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
TAM = 512                     # lado mayor de la imagen que entra a la red
DIFICIL = dict(angulo=60, escala=0.5, persp=0.0008)   # nivel "difícil" de la clase 4

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"


def preparar(img_rgb, idx):
    """Redimensiona (lado mayor = 512, múltiplos de 16) y normaliza para la red.
    Devuelve la vista y el factor de escala (para volver a píxeles originales)."""
    h, w = img_rgb.shape[:2]
    s = TAM / max(h, w)
    w2, h2 = round(w * s / 16) * 16, round(h * s / 16) * 16
    img = cv2.resize(img_rgb, (w2, h2), interpolation=cv2.INTER_AREA)
    vista = dict(img=ImgNorm(img)[None], true_shape=np.int32([[h2, w2]]),
                 idx=idx, instance=str(idx))
    return vista, img, np.array([w2 / w, h2 / h])


def mast3r_par(img1_rgb, img2_rgb):
    """Una pasada de MASt3R + matching con los descriptores."""
    v1, r1, s1 = preparar(img1_rgb, 0)
    v2, r2, s2 = preparar(img2_rgb, 1)
    out = inference([(v1, v2)], modelo, device, batch_size=1, verbose=False)
    pred1, pred2 = out["pred1"], out["pred2"]
    d1 = pred1["desc"].squeeze(0).detach()
    d2 = pred2["desc"].squeeze(0).detach()
    m1, m2 = fast_reciprocal_NNs(d1, d2, subsample_or_initxy1=8, device=device,
                                 dist="dot", block_size=2 ** 13)
    # descartar un borde de 3 px
    (h1, w1), (h2, w2) = r1.shape[:2], r2.shape[:2]
    ok = ((m1[:, 0] >= 3) & (m1[:, 0] < w1 - 3) & (m1[:, 1] >= 3) & (m1[:, 1] < h1 - 3) &
          (m2[:, 0] >= 3) & (m2[:, 0] < w2 - 3) & (m2[:, 1] >= 3) & (m2[:, 1] < h2 - 3))
    return dict(pred1=pred1, pred2=pred2, img1=r1, img2=r2, s1=s1, s2=s2,
                m1=m1[ok].astype(np.float64), m2=m2[ok].astype(np.float64))


def dibujar_matches(ax, img1, img2, p1, p2, buenos, titulo, n=80):
    """Matches lado a lado: verde = correcto/inlier, rojo = incorrecto."""
    h = max(img1.shape[0], img2.shape[0])
    pad = lambda im: np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)))
    ax.imshow(np.hstack([pad(img1), pad(img2)]))
    sel = np.random.default_rng(0).choice(len(p1), size=min(n, len(p1)), replace=False)
    for i in sel:
        ax.plot([p1[i, 0], p2[i, 0] + img1.shape[1]], [p1[i, 1], p2[i, 1]], "-",
                color="lime" if buenos[i] else "red", lw=0.8)
    ax.set_title(titulo)
    ax.axis("off")


def leer_poses(ruta):
    """key.log: por cada foto, 1 línea de índices + matriz 4x4 cámara -> mundo."""
    v = open(ruta).read().split()
    return [np.array(v[k + 3:k + 19], float).reshape(4, 4) for k in range(0, len(v), 19)]


def angulo(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


modelo = AsymmetricMASt3R.from_pretrained(MODELO).to(device).eval()

# ============================================================================
# A) Fountain: matching, F, pose métrica y profundidad métrica
# ============================================================================
datos = o3d.data.SampleFountainRGBDImages()
f1 = cv2.cvtColor(cv2.imread(datos.color_paths[I1]), cv2.COLOR_BGR2RGB)
f2 = cv2.cvtColor(cv2.imread(datos.color_paths[I2]), cv2.COLOR_BGR2RGB)
r = mast3r_par(f1, f2)
p1, p2 = r["m1"], r["m2"]
H, W = r["img1"].shape[:2]
print(f"A) Fountain fotos {I1} y {I2} ({W}x{H}):  {len(p1)} matches con descriptores")

# 1. ¿Son geométricamente consistentes? -> F con MAGSAC (como en clase 3)
cv2.setRNGSeed(0)
F, mask = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, 1.0, 0.999, 10000)
inl = mask.ravel().astype(bool)
print(f"   Inliers de F: {inl.sum()} / {len(inl)}  ({100 * inl.mean():.1f} %)")

# 2. Focal desde el pointmap (como DUSt3R): u ≈ f·X/Z + cx
X1 = r["pred1"]["pts3d"][0].numpy()                     # (H, W, 3) metros, cámara 1
pp = torch.tensor([W / 2, H / 2], dtype=torch.float32)
f_est = float(estimate_focal_knowing_depth(r["pred1"]["pts3d"], pp, focal_mode="weiszfeld"))
K = np.array([[f_est, 0, W / 2], [0, f_est, H / 2], [0, 0, 1]])
f_real = 525.0 * W / 640
print(f"   Focal estimada: {f_est:.0f} px   (real: {f_real:.0f} px)")

# 3. Pose con PnP: puntos 3D de la imagen 1 (en metros) + sus píxeles en la imagen 2
#    -> la traslación sale EN METROS (con F/E solo teníamos la dirección)
Xm = X1[p1[inl, 1].astype(int), p1[inl, 0].astype(int)]
_, rvec, tvec, _ = cv2.solvePnPRansac(Xm, p2[inl], K, None, reprojectionError=3.0,
                                      iterationsCount=1000, flags=cv2.SOLVEPNP_SQPNP)
R = cv2.Rodrigues(rvec)[0]
C2 = (-R.T @ tvec).ravel()                               # centro de la cámara 2
T = leer_poses(datos.keyframe_poses_log_path)
R_real = T[I2][:3, :3].T @ T[I1][:3, :3]
B_real = np.linalg.norm(T[I2][:3, 3] - T[I1][:3, 3])
print(f"   Rotación: {angulo(R):.1f}°  (real {angulo(R_real):.1f}°, error {angulo(R.T @ R_real):.1f}°)")
print(f"   Distancia entre cámaras: {np.linalg.norm(C2):.2f} m  (real {B_real:.2f} m)  <- ¡en metros!")

# 4. Profundidad métrica vs Kinect, SIN ajustar escala
z_real = cv2.imread(datos.depth_paths[I1], cv2.IMREAD_UNCHANGED) / 1000.0
z_real = cv2.resize(z_real, (W, H), interpolation=cv2.INTER_NEAREST)
z_est = X1[..., 2]
v = z_real > 0
absrel = np.mean(np.abs(z_est[v] - z_real[v]) / z_real[v])
print(f"   Profundidad vs Kinect sin ajustar escala: AbsRel = {absrel:.3f}"
      f"   (mediana est./real = {np.median(z_est[v] / z_real[v]):.2f})")

# ============================================================================
# B) Caso difícil de la clase 4: rotación 60°, escala 0.5, perspectiva, iluminación
# ============================================================================
g1, g2, H_real = crear_par(**DIFICIL)
e1 = cv2.cvtColor(g1, cv2.COLOR_GRAY2RGB)
e2 = cv2.cvtColor(g2, cv2.COLOR_GRAY2RGB)
rb = mast3r_par(e1, e2)
q1 = rb["m1"] / rb["s1"]                  # volver a píxeles de la imagen original
q2 = rb["m2"] / rb["s2"]
q1_proy = cv2.perspectiveTransform(q1.reshape(-1, 1, 2), H_real).reshape(-1, 2)
correcto = np.linalg.norm(q1_proy - q2, axis=1) < 3.0   # mismo criterio que la clase 4
print(f"\nB) elon.webp rotada {DIFICIL['angulo']}° y escala {DIFICIL['escala']}:")
print(f"   MASt3R crudo: {len(q1)} matches, {correcto.sum()} correctos (error < 3 px)"
      f"  ->  {100 * correcto.mean():.1f} %")
# Igual que en la clase 4: homografía con RANSAC y se cuentan los inliers correctos
cv2.setRNGSeed(0)
_, mh = cv2.findHomography(q1, q2, cv2.RANSAC, 3.0)
inl_h = mh.ravel().astype(bool)
print(f"   MASt3R tras RANSAC: {inl_h.sum()} inliers, {(correcto & inl_h).sum()} correctos")
print("   Clase 4, mismo par tras RANSAC: RootSIFT 14 correctos, SuperPoint+LightGlue 0")

# ============================================================================
# Figuras
# ============================================================================
fig, ax = plt.subplots(2, 1, figsize=(12, 9))
dibujar_matches(ax[0], r["img1"], r["img2"], p1, p2, inl,
                f"A) Fountain: {len(p1)} matches, {inl.sum()} inliers de F (se muestran 80)")
dibujar_matches(ax[1], rb["img1"], rb["img2"], rb["m1"], rb["m2"], correcto,
                f"B) Caso difícil clase 4: {correcto.sum()} / {len(q1)} correctos (verde), sin RANSAC")
plt.tight_layout()

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
lim = np.percentile(z_real[v], [2, 98])
ax[0].imshow(r["img1"]); ax[0].set_title(f"Foto {I1}")
im = ax[1].imshow(z_est, cmap="turbo", vmin=lim[0], vmax=lim[1])
ax[1].set_title("MASt3R: profundidad [m]")
ax[2].imshow(np.where(v, z_real, np.nan), cmap="turbo", vmin=lim[0], vmax=lim[1])
ax[2].set_title("Kinect: profundidad [m]")
for a in ax:
    a.axis("off")
fig.colorbar(im, ax=ax[1:], fraction=0.025, label="metros")
fig.suptitle(f"Profundidad métrica sin ajustar escala: AbsRel = {absrel:.3f}")

# ============================================================================
# Open3D: nube métrica de las dos vistas + cámaras + ejes de 10 cm
# ============================================================================
conf1 = r["pred1"]["conf"][0].numpy()
conf2 = r["pred2"]["conf"][0].numpy()
X2 = r["pred2"]["pts3d_in_other_view"][0].numpy()      # también en la cámara 1
m1, m2 = conf1 > 3, conf2 > 3
P = np.concatenate([X1[m1], X2[m2]])
Cc = np.concatenate([r["img1"][m1], r["img2"][m2]]) / 255.0
nube = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
nube.colors = o3d.utility.Vector3dVector(Cc)

ext2 = np.eye(4)
ext2[:3, :3], ext2[:3, 3] = R, tvec.ravel()
cam1 = o3d.geometry.LineSet.create_camera_visualization(W, H, K, np.eye(4), 0.1)
cam2 = o3d.geometry.LineSet.create_camera_visualization(W, H, K, ext2, 0.1)
cam1.paint_uniform_color([0.85, 0.2, 0.2])
cam2.paint_uniform_color([0.2, 0.4, 0.9])
ejes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)   # 10 cm reales

plt.show()   # cerrar las figuras para abrir la vista 3D
o3d.visualization.draw_geometries([nube, cam1, cam2, ejes],
                                  window_name="MASt3R: nube métrica (ejes = 10 cm)",
                                  width=1280, height=800)
