"""
Tutorial: Open3D y la matriz fundamental

Requisitos: pip install open3d opencv-python matplotlib numpy
Ejecutar:   python tutorial_open3d_matriz_fundamental.py

Cada plt.show() o ventana de Open3D detiene el script: ciérrala para continuar.
"""


import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d
import cv2

np.random.seed(0)
o3d.utility.random.seed(0)   # Open3D usa su propio generador aleatorio
print("Open3D", o3d.__version__, "| OpenCV", cv2.__version__)

# Modo de visualización 3D:
#   "ventana" -> o3d.visualization.draw_geometries (abre una ventana)
#   "plotly"  -> o3d.visualization.draw_plotly (Colab o navegador)
#   None      -> no mostrar 3D (útil para ejecutar sin pantalla)
MODO_3D = "ventana"

def mostrar(geoms, titulo="Open3D"):
    if MODO_3D == "ventana":
        o3d.visualization.draw_geometries(geoms, window_name=titulo)
    elif MODO_3D == "plotly":
        o3d.visualization.draw_plotly(geoms)


# ======================================================================
# 1. Escena 3D con Open3D
# ======================================================================
#
# Creamos tres objetos y una pared de fondo como mallas (`TriangleMesh`), los
# posicionamos y los muestreamos como nubes de puntos (`PointCloud`). Que
# haya profundidades distintas (de 7 a 12 m) es importante: una escena casi
# plana hace inestable la estimación de F. Cada objeto tiene un color para
# reconocerlo después en las imágenes.
#
# El sistema del mundo coincide con la cámara 1: eje Z hacia adelante, X a
# la derecha, Y hacia abajo.

def objeto_a_nube(mesh, n, color):
    pcd = mesh.sample_points_uniformly(number_of_points=n)
    pcd.paint_uniform_color(color)
    return pcd

caja = o3d.geometry.TriangleMesh.create_box(1.0, 1.0, 1.0)
caja.translate([-1.8, -0.2, 7.0])

esfera = o3d.geometry.TriangleMesh.create_sphere(radius=0.6)
esfera.translate([0.4, 0.2, 9.0])

cono = o3d.geometry.TriangleMesh.create_cone(radius=0.5, height=1.2)
cono.rotate(cono.get_rotation_matrix_from_xyz((np.pi/2, 0, 0)), center=(0, 0, 0))  # punta hacia -Y (arriba)
cono.translate([2.0, 0.8, 8.0])

pared = o3d.geometry.TriangleMesh.create_box(7.0, 4.0, 0.01)   # fondo
pared.translate([-3.5, -2.0, 12.0])

nube = (objeto_a_nube(caja,   300, [0.85, 0.2, 0.2]) +
        objeto_a_nube(esfera, 300, [0.2, 0.45, 0.85]) +
        objeto_a_nube(cono,   200, [0.2, 0.7, 0.3]) +
        objeto_a_nube(pared,  700, [0.75, 0.65, 0.45]))

X = np.asarray(nube.points)      # (N, 3) puntos 3D en el sistema del mundo
colores = np.asarray(nube.colors)
print("Puntos 3D:", X.shape)

ejes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.8)
mostrar([nube, ejes], "Escena 3D")


# ======================================================================
# 2. Dos cámaras
# ======================================================================
#
# Modelo pinhole: un punto del mundo \mathbf{X} se proyecta como
#
# \lambda\mathbf{x} = K[R \mid t]\mathbf{X}
#
# con K los intrínsecos y (R, t) la transformación mundo → cámara:
# \mathbf{X}_c = R\mathbf{X} + t.
#
# - Cámara 1: en el origen, R_1 = I, t_1 = 0.
# - Cámara 2: con centro en C_2 = (2,-0.5,1), es decir 2 m a la
# derecha, 0.5 m arriba y 1 m adelante. Su orientación se calcula con una
# función look-at para que apunte al centro de la escena; así casi todos los
# puntos se ven en ambas imágenes.
#
# Look-at: el eje z de la cámara apunta del centro C al objetivo; x =
# y_{mundo} x z y y = z x x. Las filas de R son esos
# tres ejes.
#
# Open3D dibuja cada cámara como una pirámide con
# `LineSet.create_camera_visualization`, que recibe los intrínsecos y la
# matriz extrínseca 4x4 (mundo → cámara).

W, H = 640, 480
f = 800.0
K = np.array([[f, 0, W/2],
              [0, f, H/2],
              [0, 0, 1.0]])

def mirar_hacia(C, objetivo):
    # Rotación mundo -> cámara para una cámara en C que mira hacia 'objetivo'
    z = objetivo - C
    z = z / np.linalg.norm(z)                   # eje óptico
    x = np.cross([0, 1, 0], z)                  # Y del mundo apunta hacia abajo
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])                 # filas = ejes de la cámara

# Cámara 1
R1, t1 = np.eye(3), np.zeros(3)

# Cámara 2: centro C2 en el mundo y orientación
C2 = np.array([1.0, -0.5, 1.0])
centro_escena = np.array([0.0, 0.3, 9.5])
R2 = mirar_hacia(C2, centro_escena)   # mundo -> cámara 2
t2 = -R2 @ C2                # porque X_c = R (X - C) = R X - R C

def extrinseca(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T

intr = o3d.camera.PinholeCameraIntrinsic(W, H, K)
cam1 = o3d.geometry.LineSet.create_camera_visualization(intr, extrinseca(R1, t1), scale=0.6)
cam2 = o3d.geometry.LineSet.create_camera_visualization(intr, extrinseca(R2, t2), scale=0.6)
cam1.paint_uniform_color([0, 0, 0])
cam2.paint_uniform_color([0.9, 0.5, 0])

mostrar([nube, ejes, cam1, cam2], "Escena + cámaras (negra = 1, naranja = 2)")


# ======================================================================
# 3. Proyección en las dos imágenes
# ======================================================================
#
# Proyectamos cada punto 3D en ambas cámaras. Como conocemos el índice de cada
# punto, tenemos correspondencias perfectas \mathbf{x}_1^{(i)}
# \leftrightarrow \mathbf{x}_2^{(i)} (en la práctica vendrían de un detector
# como SIFT/ORB).

def proyectar(X, K, R, t):
    Xc = (R @ X.T).T + t            # mundo -> cámara
    x = (K @ Xc.T).T
    return x[:, :2] / x[:, 2:3]     # división perspectiva

x1 = proyectar(X, K, R1, t1)
x2 = proyectar(X, K, R2, t2)

# Nos quedamos con los puntos visibles en ambas imágenes
dentro = lambda x: (x[:, 0] >= 0) & (x[:, 0] < W) & (x[:, 1] >= 0) & (x[:, 1] < H)
vis = dentro(x1) & dentro(x2)
X, colores, x1, x2 = X[vis], colores[vis], x1[vis], x2[vis]
print(f"Correspondencias visibles en ambas cámaras: {vis.sum()} de {len(vis)}")

fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, x, nombre in zip(axs, [x1, x2], ["Imagen 1", "Imagen 2"]):
    ax.scatter(x[:, 0], x[:, 1], c=colores, s=4)
    ax.set_xlim(0, W); ax.set_ylim(H, 0)   # eje y hacia abajo, como en una imagen
    ax.set_aspect(1); ax.set_title(nombre)
plt.tight_layout(); plt.show()


# ======================================================================
# 4. Matriz fundamental analítica
# ======================================================================
#
# La geometría epipolar dice que un punto \mathbf{x}_1 de la imagen 1
# debe estar en la imagen 2 sobre una recta, la línea epipolar
# \mathbf{l}_2 = F\mathbf{x}_1. Eso se resume en
#
# \mathbf{x}_2^\top F\mathbf{x}_1 = 0   (\mathbf{x} \text{ en
# coordenadas homogéneas})
#
# Si conocemos las cámaras, con el movimiento relativo R = R_2 R_1^\top,
#  t = t_2 - Rt_1:
#
# E = [t]_x R    F = K_2^{-\top} E K_1^{-1}
#
# donde E es la matriz esencial y [t]_x la matriz antisimétrica
# del producto cruz. F tiene rango 2 y se define salvo escala (7 grados
# de libertad).

def skew(v):
    return np.array([[    0, -v[2],  v[1]],
                     [ v[2],     0, -v[0]],
                     [-v[1],  v[0],     0]])

R_rel = R2 @ R1.T
t_rel = t2 - R_rel @ t1

E_true = skew(t_rel) @ R_rel
F_true = np.linalg.inv(K).T @ E_true @ np.linalg.inv(K)
F_true /= np.linalg.norm(F_true)     # fijamos la escala (norma 1)

np.set_printoptions(precision=6, suppress=True)
print("F analítica:\n", F_true)
print("Rango:", np.linalg.matrix_rank(F_true, tol=1e-10))

hom = lambda x: np.hstack([x, np.ones((len(x), 1))])
res = np.einsum('ij,jk,ik->i', hom(x2), F_true, hom(x1))   # x2^T F x1 para cada par
print("max |x2^T F x1| =", np.abs(res).max())


# ======================================================================
# 5. Estimar F solo desde las imágenes
# ======================================================================
#
# En la práctica no conocemos las cámaras: solo tenemos pares de puntos.
# Cada par da una ecuación lineal en los 9 elementos de F:
#
# x_2x_1 f_{11} + x_2y_1 f_{12} + x_2 f_{13} + y_2x_1 f_{21} + y_2y_1 f_{22}
# + y_2 f_{23} + x_1 f_{31} + y_1 f_{32} + f_{33} = 0
#
# Con \geq 8 pares armamos A\mathbf{f} = 0 y lo resolvemos con SVD.
# Algoritmo de 8 puntos normalizado (Hartley):
#
# 1. Normalizar los puntos de cada imagen (centroide en 0, distancia media
# \sqrt{2}) con matrices T_1, T_2.
# 2. Resolver A\mathbf{f}=0 por SVD (último vector singular).
# 3. Forzar rango 2 anulando el menor valor singular.
# 4. Desnormalizar: F = T_2^\top \hat F T_1.
#
# Agregamos ruido de 0.5 px para que sea realista. Como F está definida
# salvo escala, no la comparamos elemento a elemento con la analítica: medimos
# la distancia media (px) de los puntos exactos a sus líneas epipolares.

def normalizar(x):
    c = x.mean(axis=0)
    d = np.sqrt(((x - c)**2).sum(axis=1)).mean()
    s = np.sqrt(2) / d
    T = np.array([[s, 0, -s*c[0]],
                  [0, s, -s*c[1]],
                  [0, 0, 1]])
    return (T @ hom(x).T).T, T

def ocho_puntos(x1, x2):
    p1, T1 = normalizar(x1)
    p2, T2 = normalizar(x2)
    A = np.column_stack([p2[:, 0]*p1[:, 0], p2[:, 0]*p1[:, 1], p2[:, 0],
                         p2[:, 1]*p1[:, 0], p2[:, 1]*p1[:, 1], p2[:, 1],
                         p1[:, 0],          p1[:, 1],          np.ones(len(p1))])
    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)
    U, S, Vt = np.linalg.svd(F)          # forzar rango 2
    F = U @ np.diag([S[0], S[1], 0]) @ Vt
    F = T2.T @ F @ T1                    # desnormalizar
    return F / np.linalg.norm(F)

def dist_epipolar(F, x1, x2):
    # Distancia simétrica media (px) de cada punto a su línea epipolar
    l2 = (F @ hom(x1).T).T
    l1 = (F.T @ hom(x2).T).T
    d2 = np.abs(np.sum(l2 * hom(x2), 1)) / np.hypot(l2[:, 0], l2[:, 1])
    d1 = np.abs(np.sum(l1 * hom(x1), 1)) / np.hypot(l1[:, 0], l1[:, 1])
    return (d1 + d2).mean() / 2

def comparar(F_est):
    # F se define salvo escala, así que no comparamos elemento a elemento:
    # medimos qué tan bien explica las correspondencias EXACTAS (sin ruido)
    return dist_epipolar(F_est, x1, x2)

x1n = x1 + np.random.normal(0, 0.5, x1.shape)
x2n = x2 + np.random.normal(0, 0.5, x2.shape)

F_8p = ocho_puntos(x1n, x2n)
print("F estimada (8 puntos, nuestra):\n", F_8p)
print(f"Error epipolar con puntos exactos: {comparar(F_8p):.3f} px")


# ======================================================================
# Con OpenCV y valores atípicos (RANSAC)
# ======================================================================
#
# Los emparejamientos reales siempre traen errores. Contaminamos el 20% de los
# pares con correspondencias falsas y comparamos 8 puntos simple contra
# RANSAC, que busca el F con más *inliers*. Después refinamos re-
# estimando F con todos los inliers (RANSAC solo usa muestras mínimas).

x1o, x2o = x1n.copy(), x2n.copy()
n_out = int(0.2 * len(x1o))
idx = np.random.choice(len(x1o), n_out, replace=False)
x2o[idx] = np.column_stack([np.random.uniform(0, W, n_out), np.random.uniform(0, H, n_out)])

F_cv8, _ = cv2.findFundamentalMat(x1o, x2o, cv2.FM_8POINT)
F_ransac, mask = cv2.findFundamentalMat(x1o, x2o, cv2.FM_RANSAC,
                                        ransacReprojThreshold=3.0, confidence=0.999)
F_cv8 /= np.linalg.norm(F_cv8)
F_ransac /= np.linalg.norm(F_ransac)
mask = mask.ravel().astype(bool)

# Refinamiento: re-estimamos con 8 puntos usando TODOS los inliers
F_ref = ocho_puntos(x1o[mask], x2o[mask])

print(f"8 puntos con outliers      -> error epipolar: {comparar(F_cv8):8.3f} px")
print(f"RANSAC                     -> error epipolar: {comparar(F_ransac):8.3f} px")
print(f"RANSAC + 8 pts en inliers  -> error epipolar: {comparar(F_ref):8.3f} px")
detectados = set(np.where(~mask)[0]); reales = set(idx)
print(f"Inliers: {mask.sum()} de {len(mask)} | outliers reales: {n_out}, detectados correctamente: {len(detectados & reales)}")


# ======================================================================
# 6. Líneas epipolares y epipolos
# ======================================================================
#
# - Para un punto \mathbf{x}_1, su línea en la imagen 2 es \mathbf{l}_2 =
# F\mathbf{x}_1 = (a, b, c), es decir ax + by + c = 0.
# - Para un punto \mathbf{x}_2, su línea en la imagen 1 es \mathbf{l}_1 =
# F^\top\mathbf{x}_2.
# - Todas las líneas pasan por el epipolo: la proyección del centro de la
# otra cámara. Cumple F\mathbf{e}_1 = 0 y F^\top\mathbf{e}_2 = 0 (espacios
# nulos de F).
#
# La distancia de un punto a su línea epipolar es la medida de error
# habitual.

F = F_ref   # usamos la estimada desde las imágenes, no la analítica

def epipolo(M):
    e = np.linalg.svd(M)[2][-1]
    return e[:2] / e[2]

e1, e2 = epipolo(F), epipolo(F.T)
print("Epipolo imagen 1:", e1, "| proyección real del centro de la cámara 2:", proyectar(C2[None], K, R1, t1)[0])
print("Epipolo imagen 2:", e2, "| proyección real del centro de la cámara 1:", proyectar(np.zeros((1, 3)), K, R2, t2)[0])

def dibujar_lineas(ax, lineas, cols):
    xs = np.array([0, W])
    for (a, b, c), col in zip(lineas, cols):
        ax.plot(xs, -(a*xs + c)/b, color=col, lw=1)

sel = np.random.choice(np.where(mask)[0], 12, replace=False)
cols = plt.cm.tab20(np.linspace(0, 1, len(sel)))

l2 = (F @ hom(x1o[sel]).T).T      # líneas en la imagen 2
l1 = (F.T @ hom(x2o[sel]).T).T    # líneas en la imagen 1

fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for ax, x, l, nombre in [(axs[0], x1o, l1, "Imagen 1: líneas F^T x2"),
                         (axs[1], x2o, l2, "Imagen 2: líneas F x1")]:
    ax.scatter(x[:, 0], x[:, 1], c="lightgray", s=3)
    dibujar_lineas(ax, l, cols)
    ax.scatter(x[sel, 0], x[sel, 1], c=cols, s=40, edgecolor="k", zorder=3)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_aspect(1); ax.set_title(nombre)
plt.tight_layout(); plt.show()

# Error: distancia (px) de cada x2 a su línea F x1, solo inliers
L = (F @ hom(x1o[mask]).T).T
d = np.abs(np.sum(L * hom(x2o[mask]), axis=1)) / np.hypot(L[:, 0], L[:, 1])
print(f"Distancia punto-línea (inliers): media {d.mean():.3f} px, máx {d.max():.3f} px")


# ======================================================================
# 7. De F a la reconstrucción 3D
# ======================================================================
#
# Si conocemos K, pasamos de la fundamental a la esencial:
#
# E = K_2^\top F K_1
#
# De E se obtienen R y la dirección de t (`cv2.recoverPose` elige,
# entre las 4 soluciones posibles, la que deja los puntos delante de ambas
# cámaras). Luego triangulamos.
#
# Ojo: desde dos imágenes la escala es ambigua: \|t\| sale 1. Para
# comparar con la escena original la reescalamos con la línea base real (1.5
# m).

E = K.T @ F @ K
p1i, p2i = x1o[mask], x2o[mask]
_, R_est, t_est, _ = cv2.recoverPose(E, p1i, p2i, K)
t_est = t_est.ravel()

ang = np.rad2deg(np.arccos(np.clip((np.trace(R_est.T @ R_rel) - 1) / 2, -1, 1)))
print("Error de rotación (grados):", round(ang, 4))
print("Dirección de t estimada:", t_est, "| real:", t_rel / np.linalg.norm(t_rel))

P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
P2 = K @ np.hstack([R_est, t_est[:, None]])
Xh = cv2.triangulatePoints(P1, P2, p1i.T, p2i.T)
X_rec = (Xh[:3] / Xh[3]).T * np.linalg.norm(t_rel)   # escala con la línea base conocida

err = np.linalg.norm(X_rec - X[mask], axis=1)
print(f"Error 3D: mediana {np.median(err)*100:.2f} cm, media {err.mean()*100:.2f} cm")

# Comparación en Open3D: original en gris, reconstrucción con su color
original = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X))
original.paint_uniform_color([0.7, 0.7, 0.7])

reconstruida = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X_rec))
reconstruida.colors = o3d.utility.Vector3dVector(colores[mask])

cam2_est = o3d.geometry.LineSet.create_camera_visualization(
    intr, extrinseca(R_est, t_est * np.linalg.norm(t_rel)), scale=0.6)
cam2_est.paint_uniform_color([0.6, 0, 0.8])

mostrar([original, reconstruida, cam1, cam2, cam2_est],
        "Original (gris) vs reconstruida (color); cámara 2 estimada en morado")


# ======================================================================
# 8. Resumen
# ======================================================================
#
# | Concepto | Fórmula | En el código |
# |---|---|---|
# | Restricción epipolar | \mathbf{x}_2^\top F \mathbf{x}_1 = 0 |
# `einsum(...)` |
# | F desde cámaras | F = K_2^{-\top}[t]_x RK_1^{-1} | `F_true` |
# | F desde puntos | 8 puntos normalizado + rango 2 | `ocho_puntos`,
# `cv2.findFundamentalMat` |
# | Línea epipolar | \mathbf{l}_2 = F\mathbf{x}_1,  \mathbf{l}_1 =
# F^\top\mathbf{x}_2 | sección 6 |
# | Epipolos | F\mathbf{e}_1 = 0,  F^\top \mathbf{e}_2 = 0 | `epipolo()`
# |
# | Esencial | E = K_2^\top F K_1 | `cv2.recoverPose` |
#

# ======================================================================
# Ejercicios propuestos
# ======================================================================
#
# 1. Sin normalizar. Quita la normalización de `ocho_puntos` y compara el
# error con ruido de 0.5, 1 y 2 px.
# 2. Rango 2. Omite el paso que fuerza rango 2 y dibuja las líneas
# epipolares. ¿Siguen cortándose en un punto?
# 3. Movimiento puro hacia adelante. Pon `C2 = [0, 0, 1]` y `R2 = I`.
# ¿Dónde quedan los epipolos? ¿Cómo son las líneas?
# 4. Escena plana. Usa solo los puntos de una cara de la caja. ¿Por qué la
# estimación de F se vuelve inestable? (pista: homografía).
# 5. Contaminación. Sube los outliers a 50% y ajusta
# `ransacReprojThreshold`. ¿Cuándo falla RANSAC?
# 6. Datos reales. Reemplaza las proyecciones por correspondencias SIFT
# entre dos fotos (`cv2.SIFT_create`, `BFMatcher`) y reconstruye con `K`
# aproximada (f \approx ancho de la imagen).
