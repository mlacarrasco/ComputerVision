"""
YOLO + RootSIFT: primero detectar el objeto, después hacer matching solo ahí.

Problema: en una escena real, la cámara y los objetos se mueven distinto.
    - el FONDO sigue el movimiento de la cámara       -> homografía H_fondo
    - la PERSONA se mueve por su cuenta               -> homografía H_persona
Si hacemos matching en toda la imagen, RANSAC se queda con el movimiento
que tiene MÁS puntos (casi siempre el fondo) y la persona se pierde.

Solución en dos etapas:
    1. YOLO (04_yolo_identificacion.py) detecta "person" en ambas imágenes.
    2. RootSIFT (02_rootsift_matching.py) busca puntos SOLO dentro de las cajas
       (parámetro `mask` de detectAndCompute) -> matching + RANSAC.

Escena de prueba (construida para conocer la verdad):
    fondo  = foto 12 del dataset Fountain (Open3D), sin personas
    persona = recorte de data/elon.webp pegado sobre el fondo
    imagen 2: el fondo se transforma con H_fondo (la cámara gira y se acerca)
              y la persona con H_persona (gira 20° y se mueve a la izquierda),
              más un cambio de iluminación.
Como conocemos H_fondo y H_persona, sabemos exactamente qué match es correcto.

Ejecutar:  python clase_04/05_yolo_rootsift.py
"""

import importlib
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from ultralytics import YOLO

AQUI = Path(__file__).resolve().parent
CODE_DIR = AQUI.parent
# "02_rootsift_matching" empieza con número: no sirve "import 02_...", se usa importlib
rs = importlib.import_module("02_rootsift_matching")

PERSONA = 0          # clase "person" en COCO
TOL = 3.0            # un match es correcto si su error es < 3 px


# ----------------------------------------------------------------------------
# 0. Escena con dos movimientos distintos
# ----------------------------------------------------------------------------
def similitud(angulo, escala, tx, ty, centro):
    """Homografía 3x3 de rotación + escala + traslación."""
    R = cv2.getRotationMatrix2D(centro, angulo, escala)
    R[:, 2] += (tx, ty)
    return np.vstack([R, [0, 0, 1]])


def crear_escena(yolo):
    elon = cv2.imread(str(CODE_DIR / "data" / "elon.webp"))
    x0, y0, x1, y1 = yolo(elon, classes=[PERSONA], verbose=False)[0].boxes.xyxy[0].int().tolist()
    persona = cv2.resize(elon[y0:y1, x0:x1], None, fx=0.6, fy=0.6)

    fondo = cv2.imread(o3d.data.SampleFountainRGBDImages().color_paths[12])
    fondo = cv2.resize(fondo, (960, 720))
    H, W = fondo.shape[:2]
    ph, pw = persona.shape[:2]
    px, py = 560, 300                                   # dónde se pega la persona

    img1 = fondo.copy()
    img1[py:py + ph, px:px + pw] = persona
    region = np.zeros((H, W), np.uint8)
    region[py:py + ph, px:px + pw] = 255

    H_fondo = similitud(-10, 1.15, -60, -20, (W / 2, H / 2))
    H_persona = similitud(20, 0.9, -330, -60, (px + pw / 2, py + ph / 2))
    fondo2 = cv2.warpPerspective(fondo, H_fondo, (W, H))
    persona2 = cv2.warpPerspective(img1, H_persona, (W, H))
    region2 = cv2.warpPerspective(region, H_persona, (W, H))
    img2 = np.where(region2[..., None] > 0, persona2, fondo2)
    img2 = cv2.convertScaleAbs(img2, alpha=0.8, beta=25)   # cambio de iluminación
    esquinas = np.float32([[px, py], [px + pw, py], [px + pw, py + ph], [px, py + ph]])
    return img1, img2, H_fondo, H_persona, esquinas


# ----------------------------------------------------------------------------
# 1. YOLO: caja de la persona -> máscara
# ----------------------------------------------------------------------------
def detectar_persona(yolo, img):
    r = yolo(img, classes=[PERSONA], verbose=False)[0]
    if len(r.boxes) == 0:
        raise RuntimeError("YOLO no encontró ninguna persona")
    k = int(r.boxes.conf.argmax())                      # la más confiable
    x0, y0, x1, y1 = r.boxes.xyxy[k].int().tolist()
    mascara = np.zeros(img.shape[:2], np.uint8)
    mascara[y0:y1, x0:x1] = 255                         # 255 = buscar puntos aquí
    return (x0, y0, x1, y1), float(r.boxes.conf[k]), mascara


# ----------------------------------------------------------------------------
# 2. RootSIFT (con o sin máscara) + test de Lowe + RANSAC
# ----------------------------------------------------------------------------
sift = cv2.SIFT_create(nfeatures=4000)


def matching_rootsift(g1, g2, m1=None, m2=None):
    t0 = time.perf_counter()
    k1, d1 = sift.detectAndCompute(g1, m1)              # mask=None -> toda la imagen
    k2, d2 = sift.detectAndCompute(g2, m2)
    buenos, inliers, H_est = rs.hacer_matching(k1, rs.rootsift(d1), k2, rs.rootsift(d2))
    return dict(k1=k1, k2=k2, buenos=buenos, inliers=inliers, H=H_est,
                t=time.perf_counter() - t0)


def clasificar(r, H_persona, H_fondo):
    """Para cada inlier: 'persona' si respeta H_persona, 'fondo' si respeta H_fondo."""
    if not r["inliers"]:
        return np.array([], dtype="<U7")
    p1 = np.float32([r["k1"][m.queryIdx].pt for m in r["inliers"]]).reshape(-1, 1, 2)
    p2 = np.float32([r["k2"][m.trainIdx].pt for m in r["inliers"]])
    err = lambda H: np.linalg.norm(cv2.perspectiveTransform(p1, H).reshape(-1, 2) - p2, axis=1)
    return np.where(err(H_persona) < TOL, "persona", np.where(err(H_fondo) < TOL, "fondo", "error"))


def error_esquinas(H_est, H_real, esquinas):
    """Error medio (px) al proyectar las 4 esquinas de la persona con H_est vs H_real."""
    if H_est is None:
        return float("inf")
    e = esquinas.reshape(-1, 1, 2)
    return float(np.linalg.norm(cv2.perspectiveTransform(e, H_est) -
                                cv2.perspectiveTransform(e, H_real), axis=2).mean())


# ----------------------------------------------------------------------------
# Programa principal
# ----------------------------------------------------------------------------
yolo = YOLO(CODE_DIR / "yolo26n.pt")
img1, img2, H_fondo, H_persona, esquinas = crear_escena(yolo)
g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

caja1, conf1, m1 = detectar_persona(yolo, img1)
caja2, conf2, m2 = detectar_persona(yolo, img2)
print(f"YOLO: persona en imagen 1 (conf {conf1:.2f}) y en imagen 2 (conf {conf2:.2f})")

sin = matching_rootsift(g1, g2)                 # toda la imagen
con = matching_rootsift(g1, g2, m1, m2)         # solo dentro de las cajas

print(f"\n{'':22}{'keypoints':>12}{'matches':>9}{'inliers':>9}{'persona':>9}{'fondo':>7}"
      f"{'error':>7}{'err. H':>10}{'tiempo':>9}")
for nombre, r in (("RootSIFT imagen entera", sin), ("YOLO + RootSIFT", con)):
    c = clasificar(r, H_persona, H_fondo)
    eh = error_esquinas(r["H"], H_persona, esquinas)
    print(f"{nombre:22}{len(r['k1']):>6}/{len(r['k2']):<5}{len(r['buenos']):>9}{len(r['inliers']):>9}"
          f"{(c == 'persona').sum():>9}{(c == 'fondo').sum():>7}{(c == 'error').sum():>7}"
          f"{eh:>8.1f} px{1000 * r['t']:>7.0f} ms")
    r["clase"] = c
print("persona/fondo = inliers que respetan H_persona / H_fondo.  "
      "err. H = error al ubicar la persona en la imagen 2.")

# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

# 1) Detecciones de YOLO
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a, im, (x0, y0, x1, y1), cf, t in ((ax[0], img1, caja1, conf1, "Imagen 1"),
                                       (ax[1], img2, caja2, conf2, "Imagen 2")):
    a.imshow(rgb(im))
    a.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="yellow", lw=2.5))
    a.text(x0, y0 - 8, f"person {cf:.2f}", color="black", backgroundcolor="yellow", fontsize=10)
    a.set_title(f"{t}: YOLO -> caja = máscara para RootSIFT")
    a.axis("off")
plt.tight_layout()

# 2) Matches: verde = persona correcta, azul = fondo, rojo = error
colores = {"persona": "lime", "fondo": "deepskyblue", "error": "red"}
fig, ax = plt.subplots(2, 1, figsize=(13, 10))
for a, r, titulo in ((ax[0], sin, "RootSIFT en la imagen entera"), (ax[1], con, "YOLO + RootSIFT")):
    W = img1.shape[1]
    a.imshow(np.hstack([rgb(img1), rgb(img2)]))
    sel = np.random.default_rng(0).choice(len(r["inliers"]), min(80, len(r["inliers"])), replace=False)
    for i in sel:
        m = r["inliers"][i]
        (u1, v1), (u2, v2) = r["k1"][m.queryIdx].pt, r["k2"][m.trainIdx].pt
        a.plot([u1, u2 + W], [v1, v2], "-", color=colores[r["clase"][i]], lw=0.9)
    n = {k: int((r["clase"] == k).sum()) for k in colores}
    a.set_title(f"{titulo}: {len(r['inliers'])} inliers -> persona {n['persona']} (verde), "
                f"fondo {n['fondo']} (azul), error {n['error']} (rojo)")
    a.axis("off")
plt.tight_layout()

# 3) ¿Dónde quedó la persona? Esquinas proyectadas con cada H
fig, a = plt.subplots(figsize=(8, 6))
a.imshow(rgb(img2))
for H_, col, et in ((H_persona, "lime", "real"), (sin["H"], "red", "imagen entera"),
                    (con["H"], "yellow", "YOLO + RootSIFT")):
    if H_ is None:
        continue
    q = cv2.perspectiveTransform(esquinas.reshape(-1, 1, 2), H_).reshape(-1, 2)
    a.plot(*np.vstack([q, q[:1]]).T, color=col, lw=2.5 if et == "real" else 2,
           ls="--" if et == "YOLO + RootSIFT" else "-", label=et)
a.legend(loc="lower right")
a.set_title("La persona en la imagen 2 según la homografía estimada")
a.axis("off")
plt.tight_layout()

plt.show()
