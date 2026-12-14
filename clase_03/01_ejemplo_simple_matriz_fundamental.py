"""
Ejemplo simple: Open3D + matriz fundamental

Idea: un cubo en 3D visto por dos cámaras. Si un punto aparece en x1 en la
imagen 1, en la imagen 2 debe estar sobre la línea epipolar l2 = F x1.
Es decir:  x2^T F x1 = 0

Requisitos: pip install open3d opencv-python matplotlib numpy plotly

Google Colab:
    1. Subir este archivo (panel Archivos, a la izquierda) o clonar el repositorio.
    2. En una celda:   !pip install -q open3d
                       %run 01_ejemplo_simple_matriz_fundamental.py
    En Colab no se pueden abrir ventanas de Open3D: la vista 3D (paso 5) se
    dibuja con Plotly dentro de la celda. En el computador se usa Open3D.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d
import cv2

EN_COLAB = "google.colab" in sys.modules

o3d.utility.random.seed(0)

# ---------------------------------------------------------------
# 1. Escena 3D: puntos sobre un cubo (con Open3D)
# ---------------------------------------------------------------
cubo = o3d.geometry.TriangleMesh.create_box(1, 1, 1)
cubo.translate([-0.5, -0.5, 4])                 # cubo a 4 m frente a la cámara 1
nube = cubo.sample_points_uniformly(number_of_points=400)
nube.paint_uniform_color([0.2, 0.4, 0.9])
X = np.asarray(nube.points)                     # (400, 3) puntos 3D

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
# 5. Ver la escena y las cámaras en 3D
#    Computador: ventana de Open3D.  Colab: Plotly dentro de la celda.
# ---------------------------------------------------------------
def camara(R, t, color):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    intr = o3d.camera.PinholeCameraIntrinsic(640, 480, K)
    cam = o3d.geometry.LineSet.create_camera_visualization(intr, T, scale=0.5)
    cam.paint_uniform_color(color)
    return cam

cam1, cam2 = camara(R1, t1, [0, 0, 0]), camara(R2, t2, [1, 0.5, 0])
titulo = "Cubo y dos cámaras (negra = 1, naranja = 2)"

if not EN_COLAB:
    ejes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    o3d.visualization.draw_geometries([nube, ejes, cam1, cam2], window_name=titulo)
else:
    import plotly.graph_objects as go

    def lineas(cam, color, nombre):             # LineSet de Open3D -> segmentos de Plotly
        P, L = np.asarray(cam.points), np.asarray(cam.lines)
        xs, ys, zs = [], [], []
        for i, j in L:                          # None corta la línea entre segmentos
            xs += [P[i, 0], P[j, 0], None]; ys += [P[i, 1], P[j, 1], None]; zs += [P[i, 2], P[j, 2], None]
        return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=4), name=nombre)

    puntos = go.Scatter3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], mode="markers",
                          marker=dict(size=2, color="royalblue"), name="cubo")
    fig = go.Figure([puntos, lineas(cam1, "black", "cámara 1"), lineas(cam2, "orange", "cámara 2")])
    fig.update_layout(scene=dict(aspectmode="data", camera=dict(up=dict(x=0, y=-1, z=0))),
                      height=550, margin=dict(l=0, r=0, t=30, b=0), title=titulo)
    fig.show()
