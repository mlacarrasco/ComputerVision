"""
Matriz fundamental entre dos imágenes y reconstrucción 3D con Open3D.

Pasos:
  1. SIFT + matching (test de razón de Lowe)
  2. F robusta con MAGSAC (variante de RANSAC)  ->  x2ᵀ F x1 = 0
  3. Líneas epipolares sobre ambas imágenes
  4. E = Kᵀ F K  ->  pose relativa (R, t)
  5. Triangulación de los inliers
  6. Nube de puntos + cámaras en Open3D

Imágenes: dataset "Fountain" de Open3D (Kinect, 640x480). Se descarga solo la
primera vez. Trae la K real de la cámara y la pose real de cada foto, así que
podemos comparar la rotación estimada con la verdadera.
Par por defecto: fotos 12 y 18 -> la cámara gira ~41° y se mueve ~45 cm.

Ejecutar:  python clase_03/02_fundamental_open3d.py
Para probar otro par, cambia I1 e I2 abajo (0..32).

Google Colab:
    1. Subir este archivo (panel Archivos, a la izquierda) o clonar el repositorio.
    2. En una celda:   !pip install -q open3d
                       %run 02_fundamental_open3d.py
    En Colab no se pueden abrir ventanas de Open3D: la vista 3D (paso 6) se
    dibuja con Plotly dentro de la celda. En el computador se usa Open3D.
"""

import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

EN_COLAB = "google.colab" in sys.modules
# ----------------------------------------------------------------------------
# Parámetros (editar aquí)
# ----------------------------------------------------------------------------
I1, I2 = 12, 18   # índices de las dos fotos del dataset
RAZON = 0.75     # test de razón de Lowe
UMBRAL = 1.0     # umbral RANSAC en píxeles


def dibujar_epipolares(img1, img2, p1, p2, F, n=20):
    """Dibuja n líneas epipolares: l2 = F x1 en la imagen 2, l1 = Fᵀ x2 en la imagen 1."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(p1), size=min(n, len(p1)), replace=False)
    a, b = img1.copy(), img2.copy()
    w = img1.shape[1]
    l1 = cv2.computeCorrespondEpilines(p2[idx].reshape(-1, 1, 2), 2, F).reshape(-1, 3)
    l2 = cv2.computeCorrespondEpilines(p1[idx].reshape(-1, 1, 2), 1, F).reshape(-1, 3)
    for k, i in enumerate(idx):
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        for img, (A, B, C), p in ((a, l1[k], p1[i]), (b, l2[k], p2[i])):
            # recta A·x + B·y + C = 0  ->  y = -(A·x + C) / B
            cv2.line(img, (0, int(-C / B)), (w, int(-(A * w + C) / B)), color, 2)
            cv2.circle(img, (int(p[0]), int(p[1])), 5, color, -1)
    return a, b


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def leer_poses(ruta):
    """key.log: por cada foto, 1 línea de índices + matriz 4x4 cámara -> mundo."""
    v = open(ruta).read().split()
    return [np.array(v[k + 3:k + 19], float).reshape(4, 4) for k in range(0, len(v), 19)]


def angulo(R):
    """Ángulo (grados) de una matriz de rotación."""
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


# ----------------------------------------------------------------------------
# 0. Imágenes
# ----------------------------------------------------------------------------
datos = o3d.data.SampleFountainRGBDImages()
img1 = cv2.imread(datos.color_paths[I1])
img2 = cv2.imread(datos.color_paths[I2])
h, w = img1.shape[:2]
g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].imshow(rgb(img1)); ax[0].set_title(f"Imagen 1 (foto {I1})")
ax[1].imshow(rgb(img2)); ax[1].set_title(f"Imagen 2 (foto {I2})")
for a in ax:
    a.axis("off")
plt.tight_layout()

# ----------------------------------------------------------------------------
# 1. SIFT + matching
# ----------------------------------------------------------------------------
sift = cv2.SIFT_create(nfeatures=8000)
k1, d1 = sift.detectAndCompute(g1, None)
k2, d2 = sift.detectAndCompute(g2, None)
knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
buenos = [m for m, n in knn if m.distance < RAZON * n.distance]
p1 = np.float64([k1[m.queryIdx].pt for m in buenos])
p2 = np.float64([k2[m.trainIdx].pt for m in buenos])
print(f"Keypoints: {len(k1)} / {len(k2)}  ->  matches: {len(buenos)}")

# ----------------------------------------------------------------------------
# 2. Matriz fundamental robusta (MAGSAC: RANSAC mejorado, menos sensible al umbral)
# ----------------------------------------------------------------------------
cv2.setRNGSeed(0)   # misma muestra aleatoria en cada ejecución
F, mask = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, UMBRAL, 0.999, 10000)
inl = mask.ravel().astype(bool)
p1i, p2i = p1[inl], p2[inl]

# Comprobación: x2 debe caer sobre la recta l2 = F x1  (x2ᵀ F x1 = 0)
x1 = np.hstack([p1i, np.ones((len(p1i), 1))])
x2 = np.hstack([p2i, np.ones((len(p2i), 1))])
l2 = (F @ x1.T).T
dist = np.abs(np.sum(x2 * l2, axis=1)) / np.hypot(l2[:, 0], l2[:, 1])   # distancia punto-recta

np.set_printoptions(precision=6, suppress=True)
print(f"Inliers de F: {inl.sum()} / {len(inl)}  ({100 * inl.mean():.1f} %)")
print(f"Distancia mediana de x2 a su línea epipolar: {np.median(dist):.2f} px")
print(f"rank(F) = {np.linalg.matrix_rank(F)}")
print("F =\n", F)

# Matches: inliers en verde, outliers en rojo (se dibuja una muestra de 80 para que se vea)
rng = np.random.default_rng(1)
m_in = [m for m, ok in zip(buenos, inl) if ok]
m_out = [m for m, ok in zip(buenos, inl) if not ok]
muestra = lambda lista: [lista[i] for i in rng.choice(len(lista), min(80, len(lista)), replace=False)]
vis_in = cv2.drawMatches(img1, k1, img2, k2, muestra(m_in), None, matchColor=(0, 200, 0),
                         flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
vis_out = cv2.drawMatches(img1, k1, img2, k2, muestra(m_out), None, matchColor=(0, 0, 255),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
fig, ax = plt.subplots(2, 1, figsize=(12, 9))
ax[0].imshow(rgb(vis_in)); ax[0].set_title(f"Inliers de F: {inl.sum()} (se muestran {min(80, inl.sum())})")
ax[1].imshow(rgb(vis_out)); ax[1].set_title(f"Outliers descartados por MAGSAC: {(~inl).sum()} (se muestran {min(80, (~inl).sum())})")
for a in ax:
    a.axis("off")
plt.tight_layout()

# ----------------------------------------------------------------------------
# 3. Líneas epipolares
# ----------------------------------------------------------------------------
e1, e2 = dibujar_epipolares(img1, img2, p1i, p2i, F)
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].imshow(rgb(e1)); ax[0].set_title("Imagen 1: líneas l1 = Fᵀ x2")
ax[1].imshow(rgb(e2)); ax[1].set_title("Imagen 2: líneas l2 = F x1")
for a in ax:
    a.axis("off")
fig.suptitle("Cada punto está sobre la línea epipolar de su pareja")
plt.tight_layout()

# ----------------------------------------------------------------------------
# 4. Matriz esencial y pose relativa
# ----------------------------------------------------------------------------
K = np.array([[525.0, 0, 319.5],          # K real del Kinect (f = 525 px)
              [0, 525.0, 239.5],
              [0, 0, 1]])
E = K.T @ F @ K
_, R, t, _ = cv2.recoverPose(E, p1i, p2i, K)

# Pose real a partir de las poses del dataset (cámara -> mundo)
T = leer_poses(datos.keyframe_poses_log_path)
R_real = T[I2][:3, :3].T @ T[I1][:3, :3]
B_real = np.linalg.norm(T[I2][:3, 3] - T[I1][:3, 3])
print(f"\nRotación estimada: {angulo(R):.1f}°   real: {angulo(R_real):.1f}°"
      f"   (error {angulo(R.T @ R_real):.1f}°)")
print(f"Separación real entre cámaras: {B_real:.2f} m  (con F solo se recupera la dirección de t)")

# ----------------------------------------------------------------------------
# 5. Triangulación
# ----------------------------------------------------------------------------
P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])    # cámara 1 en el origen
P2 = K @ np.hstack([R, t])                           # cámara 2
Xh = cv2.triangulatePoints(P1, P2, p1i.T, p2i.T)
X = (Xh[:3] / Xh[3]).T

ok = X[:, 2] > 0                                     # delante de la cámara
ok &= np.linalg.norm(X, axis=1) < np.percentile(np.linalg.norm(X[ok], axis=1), 95)
X, pc = X[ok], p1i[ok]
colores = img1[pc[:, 1].astype(int), pc[:, 0].astype(int), ::-1] / 255.0
print(f"Puntos 3D: {len(X)}")

# ----------------------------------------------------------------------------
# 6. Open3D: nube + cámaras
# ----------------------------------------------------------------------------
pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))
pcd.colors = o3d.utility.Vector3dVector(colores)

escala = 0.25 * np.median(X[:, 2])
cam1 = o3d.geometry.LineSet.create_camera_visualization(w, h, K, np.eye(4), escala)
cam1.paint_uniform_color([0.85, 0.2, 0.2])           # rojo
ext2 = np.eye(4)
ext2[:3, :3], ext2[:3, 3] = R, t.ravel()
cam2 = o3d.geometry.LineSet.create_camera_visualization(w, h, K, ext2, escala)
cam2.paint_uniform_color([0.2, 0.4, 0.9])            # azul

titulo = "Cámara 1 (rojo), cámara 2 (azul)"
if not EN_COLAB:
    plt.show()   # cerrar las figuras para abrir la vista 3D
    o3d.visualization.draw_geometries(
        [pcd, cam1, cam2],
        window_name=titulo,
        width=1280, height=800,
        front=[0, -0.3, -1], lookat=np.median(X, axis=0), up=[0, -1, 0], zoom=0.6,
    )
else:
    # Colab: misma escena con Plotly (se puede rotar con el mouse)
    import plotly.graph_objects as go
    plt.show()

    def lineas(cam, color, nombre):             # LineSet de Open3D -> segmentos de Plotly
        P, L = np.asarray(cam.points), np.asarray(cam.lines)
        xs, ys, zs = [], [], []
        for i, j in L:                          # None corta la línea entre segmentos
            xs += [P[i, 0], P[j, 0], None]; ys += [P[i, 1], P[j, 1], None]; zs += [P[i, 2], P[j, 2], None]
        return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=4), name=nombre)

    rgb_txt = [f"rgb({int(255 * r)},{int(255 * g)},{int(255 * b)})" for r, g, b in colores]
    nube = go.Scatter3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], mode="markers",
                        marker=dict(size=2, color=rgb_txt), name="puntos 3D")
    fig = go.Figure([nube, lineas(cam1, "red", "cámara 1"), lineas(cam2, "blue", "cámara 2")])
    fig.update_layout(scene=dict(aspectmode="data", camera=dict(up=dict(x=0, y=-1, z=0),
                                                                eye=dict(x=0, y=-0.6, z=-1.6))),
                      height=600, margin=dict(l=0, r=0, t=30, b=0), title=titulo)
    fig.show()
