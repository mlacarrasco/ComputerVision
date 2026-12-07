"""
vcutils.py - Utilidades comunes para los códigos del curso
"Visión por Computador" (UDP, 1er semestre 2012 - Miguel Carrasco).

Equivalencias MATLAB -> Python usadas en todo el curso:

    imread          -> cv2.imread / matplotlib.pyplot.imread  (ver `leer_imagen`)
    imshow(I, [])   -> plt.imshow(I, cmap='gray')             (auto escala)
    cart2pol        -> `cart2pol` (definida aquí)
    deg2rad         -> np.deg2rad
    cross(a, b)     -> np.cross(a, b)
    svd(A)          -> np.linalg.svd(A)  (OJO: numpy devuelve V^T, no V)
    A \\ b           -> np.linalg.solve / np.linalg.lstsq
    fminsearch      -> scipy.optimize.minimize(method='Nelder-Mead')
    ginput          -> plt.ginput  (ver `seleccionar_puntos`)
    getframe        -> plt.pause

Todos los scripts del directorio `code/` importan este módulo
agregando la carpeta `code/` al `sys.path`.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR / "data"


# ---------------------------------------------------------------------------
# Imágenes y gráficos
# ---------------------------------------------------------------------------
def leer_imagen(nombre: str, gris: bool = False) -> np.ndarray:
    """Lee una imagen de la carpeta data/ (o una ruta) y la devuelve en RGB
    (uint8). Si `gris` es True, se convierte a escala de grises.
    Equivale a `imread` (+ `rgb2gray`) de MATLAB."""
    import cv2

    ruta = Path(nombre)
    if not ruta.exists():
        ruta = DATA_DIR / nombre
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró la imagen: {nombre}")
    img = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"No se pudo leer la imagen: {ruta}")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if gris:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


def cameraman() -> np.ndarray:
    """Imagen 'cameraman.tif' de MATLAB (256x256, uint8)."""
    return leer_imagen("cameraman.png", gris=True)


def es_interactivo() -> bool:
    """True si matplotlib usa un backend con ventanas (no 'Agg')."""
    import matplotlib

    return matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template")


def pausa(t: float = 0.05) -> None:
    """Equivalente a `getframe` / `pause` para animaciones."""
    import matplotlib.pyplot as plt

    if es_interactivo():
        plt.pause(t)


def mostrar() -> None:
    """plt.show() solo cuando hay backend interactivo."""
    import matplotlib.pyplot as plt

    if es_interactivo() and not os.environ.get("VC_NO_SHOW"):
        plt.show()


def seleccionar_puntos(n: int, defecto, titulo: str = "") -> np.ndarray:
    """Equivalente a `ginput(n)`. Si no hay backend interactivo, devuelve
    `defecto` (array n x 2 con coordenadas x, y)."""
    import matplotlib.pyplot as plt

    if es_interactivo() and not os.environ.get("VC_NO_SHOW"):
        if titulo:
            plt.title(titulo)
        pts = plt.ginput(n, timeout=0)
        if len(pts) == n:
            return np.asarray(pts, dtype=float)
    return np.asarray(defecto, dtype=float)


# ---------------------------------------------------------------------------
# Geometría proyectiva
# ---------------------------------------------------------------------------
def cart2pol(x, y):
    """[th, r] = cart2pol(x, y) de MATLAB."""
    return np.arctan2(y, x), np.hypot(x, y)


def pol2cart(th, r):
    return r * np.cos(th), r * np.sin(th)


def homog(p) -> np.ndarray:
    """Agrega una coordenada 1 a cada fila (N x d -> N x d+1)."""
    p = np.atleast_2d(np.asarray(p, dtype=float))
    return np.hstack([p, np.ones((p.shape[0], 1))])


def deshomog(p) -> np.ndarray:
    """Divide por la última coordenada (N x d+1 -> N x d)."""
    p = np.atleast_2d(np.asarray(p, dtype=float))
    return p[:, :-1] / p[:, -1:]


def antisimetrica(u) -> np.ndarray:
    """Matriz antisimétrica [u]x tal que [u]x @ v = cross(u, v)."""
    u1, u2, u3 = np.asarray(u, dtype=float).ravel()[:3]
    return np.array([[0, -u3, u2],
                     [u3, 0, -u1],
                     [-u2, u1, 0]])


def rot_x(w):
    c, s = np.cos(w), np.sin(w)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(w):
    c, s = np.cos(w), np.sin(w)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(w):
    c, s = np.cos(w), np.sin(w)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotacion_calibracion(wx, wy, wz) -> np.ndarray:
    """Matriz de rotación R' empleada en las clases de calibración
    (funcion_J.m / matriz_S.m):  R' = R'x(wx) * R'y(wy) * R'z(wz) con la
    convención de rotación del sistema de coordenadas (ángulos negativos)."""
    cx, sx = np.cos(wx), np.sin(wx)
    cy, sy = np.cos(wy), np.sin(wy)
    cz, sz = np.cos(wz), np.sin(wz)
    return np.array([
        [cy * cz, cy * sz, -sy],
        [sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy],
        [cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy],
    ])


def normalizar_puntos(pts):
    """Normalización (pre-conditioning) de Hartley vista en la clase 15.

    pts: N x 2 (coordenadas cartesianas).
    Devuelve (pts_norm N x 2, T 3x3) tal que  homog(pts_norm)^T = T @ homog(pts)^T
    con centroide en el origen y RMS de las coordenadas = sqrt(2)
    (rms = sqrt(sum(C(:).^2)/length(C(:))), igual que normalizacion.m).
    """
    pts = np.asarray(pts, dtype=float)
    p = pts.mean(axis=0)
    C = pts - p
    rms = np.sqrt(np.mean(C ** 2))
    s = np.sqrt(2) / rms
    T = np.array([[s, 0, -s * p[0]],
                  [0, s, -s * p[1]],
                  [0, 0, 1]])
    return C * s, T


def escena_sintetica(n=60, ruido=0.5, n_vistas=3, frac_outliers=0.0, semilla=0):
    """Genera una escena 3D y sus proyecciones en `n_vistas` cámaras.

    Devuelve un diccionario con:
      P   : lista de matrices de proyección 3x4
      M   : puntos 3D (n x 3)
      m   : lista de puntos 2D por vista (n x 2) con ruido gaussiano
      outlier : máscara booleana de puntos corrompidos (en la última vista)
    """
    rng = np.random.default_rng(semilla)
    K = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1.0]])
    poses = [
        (np.eye(3), np.zeros(3)),
        (rot_y(np.deg2rad(-12)) @ rot_x(np.deg2rad(4)), np.array([2.0, 0.3, 0.2])),
        (rot_y(np.deg2rad(-25)) @ rot_z(np.deg2rad(3)), np.array([4.0, -0.2, 0.8])),
    ][:n_vistas]
    P = [K @ np.hstack([R, (-R @ C)[:, None]]) for R, C in poses]
    M = np.c_[rng.uniform(-3, 5, n), rng.uniform(-2, 2, n), rng.uniform(8, 14, n)]
    m = []
    for Pk in P:
        x = homog(M) @ Pk.T
        m.append(x[:, :2] / x[:, 2:] + rng.normal(0, ruido, (n, 2)))
    outlier = np.zeros(n, bool)
    if frac_outliers > 0:
        outlier[rng.choice(n, int(round(frac_outliers * n)), replace=False)] = True
        for k in range(1, n_vistas):
            m[k][outlier] = rng.uniform([0, 0], [640, 480], (outlier.sum(), 2))
    return {"P": P, "M": M, "m": m, "outlier": outlier, "K": K}


def F_desde_camaras(A, B):
    """F = [e2]x B A+  (clase 14), con m2^T F m1 = 0."""
    _, _, Vt = np.linalg.svd(A)
    e2 = B @ Vt[-1]
    F = antisimetrica(e2) @ B @ np.linalg.pinv(A)
    return F / np.linalg.norm(F)


def linea_epipolar_extremos(l, ancho):
    """Puntos (x0,y0), (x1,y1) de la recta l=[a,b,c] (ax+by+c=0) en x=1..ancho."""
    a, b, c = l
    x0, x1 = 1.0, float(ancho)
    return (x0, -(a * x0 + c) / b), (x1, -(a * x1 + c) / b)
