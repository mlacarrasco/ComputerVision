"""
Clase 05 - Jerarquía de transformaciones 2D
Fuente: clases/05_transformaciones_2D.pdf

  Euclidiana :  [x' y' 1]^T = [[R t],[0 1]] [x y 1]^T          (3 g.l.)
  Similitud  :  [[s*R t],[0 1]]                                 (4 g.l.)
  Afín       :  [[a11 a12 tx],[a21 a22 ty],[0 0 1]]             (6 g.l.)
  General    :  H 3x3 (proyectiva / homografía)                 (8 g.l.)

También se verifica lo demostrado en la clase:  la inversa de una
transformación euclidiana es  R' = R^T,  t' = -R^T t.
"""
import matplotlib.pyplot as plt
import numpy as np

from vcutils import mostrar


def euclidiana(theta, tx, ty):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, tx], [s, c, ty], [0, 0, 1]])


def similitud(s, theta, tx, ty):
    H = euclidiana(theta, tx, ty)
    H[:2, :2] *= s
    return H


def afin(a11, a12, a21, a22, tx, ty):
    return np.array([[a11, a12, tx], [a21, a22, ty], [0, 0, 1]])


def general(h):
    H = np.asarray(h, float).reshape(3, 3)
    return H / H[2, 2]


def aplicar(H, pts):
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    return ph[:, :2] / ph[:, 2:]


if __name__ == "__main__":
    # Figura de prueba: un cuadrado con una "casa"
    pts = np.array([[0, 0], [2, 0], [2, 2], [1, 3], [0, 2], [0, 0]], float)

    T = {
        "Euclidiana": euclidiana(np.deg2rad(30), 3, 1),
        "Similitud": similitud(1.5, np.deg2rad(30), 3, 1),
        "Afín": afin(1.2, 0.6, -0.2, 0.9, 3, 1),
        "General": general([1.0, 0.2, 3, 0.1, 1.1, 1, 0.08, 0.05, 1]),
    }

    # Inversa de la euclidiana
    E = T["Euclidiana"]
    R, t = E[:2, :2], E[:2, 2]
    Einv = np.eye(3)
    Einv[:2, :2] = R.T
    Einv[:2, 2] = -R.T @ t
    print("E * E^-1 (R' = R^T, t' = -R^T t) =\n", np.round(E @ Einv, 12))

    plt.figure("Jerarquía de transformaciones", figsize=(12, 3.5))
    for k, (nombre, H) in enumerate(T.items()):
        plt.subplot(1, 4, k + 1)
        plt.plot(pts[:, 0], pts[:, 1], "b-o", label="original")
        q = aplicar(H, pts)
        plt.plot(q[:, 0], q[:, 1], "r-o", label="transformada")
        plt.title(nombre)
        plt.axis("equal")
        plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
