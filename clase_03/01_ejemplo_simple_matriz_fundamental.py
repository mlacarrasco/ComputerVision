"""
Ejemplo simple: Open3D + matriz fundamental

Idea: un cubo en 3D visto por dos cámaras. Si un punto aparece en x1 en la
imagen 1, en la imagen 2 debe estar sobre la línea epipolar l2 = F x1.
Es decir:  x2^T F x1 = 0

Requisitos: pip install open3d opencv-python matplotlib numpy
"""
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d
import cv2

o3d.utility.random.seed(0)

# ---------------------------------------------------------------
# 1. Escena 3D: puntos sobre un cubo (con Open3D)
# ---------------------------------------------------------------
cubo = o3d.geometry.TriangleMesh.create_box(1, 1, 1)
cubo.translate([-0.5, -0.5, 4])                 # cubo a 4 m frente a la cámara 1
nube = cubo.sample_points_uniformly(number_of_points=400)
nube.paint_uniform_color([0.2, 0.4, 0.9])
X = np.asarray(nube.points)                     # (40, 3) puntos 3D

# ---------------------------------------------------------------
# 2. Dos cámaras:  x = K [R | t] X
# ---------------------------------------------------------------
K = np.array([[800, 0, 320],
              [0, 800, 240],
              [0,   0,   1]], dtype=float)

R1, t1 = np.eye(3), np.zeros(3)                 # cámara 1 en el origen

a = np.deg2rad(10)                              # cámara 2: girada 10° en Y (hacia el cubo)
R2 = np.array([[ np.cos(a), 0, np.sin(a)],
               [ 0,         1, 0        ],
               [-np.sin(a), 0, np.cos(a)]])
t2 = -R2 @ np.array([1.0, 0, 0])                # y desplazada 1 m a la derecha

def proyectar(X, R, t):
    x = (K @ (R @ X.T + t[:, None])).T
    return x[:, :2] / x[:, 2:]                  # división por z

x1 = proyectar(X, R1, t1)
x2 = proyectar(X, R2, t2)

# ---------------------------------------------------------------
# 3. Matriz fundamental
# ---------------------------------------------------------------
def skew(v):                                    # [t]x : producto cruz como matriz
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])

# a) Conociendo las cámaras:  F = K^-T [t]x R K^-1
R = R2 @ R1.T
t = t2 - R @ t1
Kinv = np.linalg.inv(K)
F_teo = Kinv.T @ skew(t) @ R @ Kinv
F_teo /= F_teo[2, 2]

# b) Solo con los puntos de las imágenes (algoritmo de 8 puntos)
F_est, _ = cv2.findFundamentalMat(x1, x2, cv2.FM_8POINT)
F_est /= F_est[2, 2]

np.set_printoptions(precision=6, suppress=True)
print("F teórica:\n", F_teo)
print("F estimada:\n", F_est)

# Verificación: x2^T F x1 debe ser ~0 para todos los puntos
h = lambda x: np.hstack([x, np.ones((len(x), 1))])     # a coordenadas homogéneas
print("max |x2^T F x1| =", np.abs(np.sum(h(x2) * (F_est @ h(x1).T).T, axis=1)).max())

# ---------------------------------------------------------------
# 4. Líneas epipolares en la imagen 2:  l2 = F x1 = (a, b, c) -> ax + by + c = 0
# ---------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].scatter(x1[:, 0], x1[:, 1], c="gray", s=10)
axs[1].scatter(x2[:, 0], x2[:, 1], c="gray", s=10)

colores = plt.cm.tab10(np.arange(5))
xs = np.array([0, 640])
for i, col in zip(range(5), colores):           # 5 puntos de ejemplo
    a_, b_, c_ = F_est @ h(x1[i:i+1])[0]
    axs[0].scatter(*x1[i], color=col, s=60, edgecolor="k")
    axs[1].scatter(*x2[i], color=col, s=60, edgecolor="k")
    axs[1].plot(xs, -(a_ * xs + c_) / b_, color=col)   # el punto cae sobre su línea

for ax, titulo in zip(axs, ["Imagen 1: puntos x1", "Imagen 2: puntos x2 y líneas F·x1"]):
    ax.set_xlim(0, 640); ax.set_ylim(480, 0); ax.set_aspect(1); ax.set_title(titulo)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# 5. Ver la escena y las cámaras en 3D con Open3D
# ---------------------------------------------------------------
def camara(R, t, color):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    intr = o3d.camera.PinholeCameraIntrinsic(640, 480, K)
    cam = o3d.geometry.LineSet.create_camera_visualization(intr, T, scale=0.5)
    cam.paint_uniform_color(color)
    return cam

ejes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
o3d.visualization.draw_geometries([nube, ejes, camara(R1, t1, [0, 0, 0]), camara(R2, t2, [1, 0.5, 0])],
                                  window_name="Cubo y dos cámaras (negra = 1, naranja = 2)")
