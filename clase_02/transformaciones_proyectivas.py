"""
Clase 04 - Transformaciones proyectivas (homografías 2D)
Fuente: clases/04_transformaciones_proyectivas.pdf

Contenidos reconstruidos:
 1. Intersección de rectas:  5x + 4y = 1,  3x - 2y = -1
        l1 x l2 = [2 -8 -22]  ->  (x, y) = (-0.0909, 0.3636)
 2. Recta que pasa por dos puntos:  l = m x m'
 3. Transformación proyectiva  m' = H m   (y  m = H^-1 m')
    Las rectas se transforman como  l' = H^-T l
 4. Caso particular de proyección central entre planos paralelos:
        H = [[f2/f1, 0, 0], [0, f2/f1, 0], [0, 0, 1]]
 5. Estimación de H a partir de n >= 4 correspondencias (h33 = 1):
        [x y 1 0 0 0 -x'x -x'y] h = x'
        [0 0 0 x y 1 -y'x -y'y] h = y'
        A c = b   ->   c = (A^T A)^-1 A^T b
"""

import matplotlib.pyplot as plt
import numpy as np
import cv2

# ------------------------------------------------------------------ 1 y 2
def interseccion(l1, l2):
    m = np.cross(l1, l2)
    return m, m[:2] / m[2]


def graficar_rectas(rectas, nombres=None, punto=None, lim=(-1, 1), ax=None):
    """Dibuja rectas homogéneas l = [a, b, c] (a x + b y + c = 0) en el plano.
    punto: (x, y) opcional a marcar (p.ej. la intersección)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    t = np.linspace(lim[0], lim[1], 200)
    for k, (a, b, c) in enumerate(rectas):
        nombre = nombres[k] if nombres else f"l{k + 1}"
        etiqueta = f"{nombre}: {a:g}x + {b:g}y + {c:g} = 0"
        if abs(b) > 1e-12:                       # y = -(a x + c) / b
            ax.plot(t, -(a * t + c) / b, label=etiqueta)
        else:                                    # recta vertical x = -c / a
            ax.axvline(-c / a, label=etiqueta)
    if punto is not None:
        ax.plot(*punto, "ko")
        ax.annotate(f"({punto[0]:.4f}, {punto[1]:.4f})", punto,
                    textcoords="offset points", xytext=(8, 8))
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right")
    ax.set_title("Intersección de rectas: m = l1 x l2")
    return ax


# ------------------------------------------------------------------ 3
def transformar_puntos(H, pts):
    """pts: N x 2  ->  N x 2 transformados con m' = H m."""
    ph = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return ph[:, :2] / ph[:, 2:]


def graficar_puntos_recta(puntos, recta, nombres, nombre_recta, titulo,
                          color="C0", ax=None, margen=1.0):
    """Dibuja puntos homogéneos (se normalizan) y la recta l = [a, b, c]."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    xy = np.array([p[:2] / p[2] for p in puntos])
    x0, x1 = xy[:, 0].min() - margen, xy[:, 0].max() + margen
    a, b, c = recta
    etiqueta = f"{nombre_recta}: {a:.4g}x {b:+.4g}y {c:+.4g} = 0"
    if abs(b) > 1e-12:
        t = np.linspace(x0, x1, 200)
        ax.plot(t, -(a * t + c) / b, color=color, label=etiqueta)
    else:
        ax.axvline(-c / a, color=color, label=etiqueta)
    for (x, y), nombre in zip(xy, nombres):
        ax.plot(x, y, "ko")
        ax.annotate(f"{nombre} ({x:.3f}, {y:.3f})", (x, y),
                    textcoords="offset points", xytext=(8, -14))
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper left")
    ax.set_title(titulo)
    return ax


# ------------------------------------------------------------------ 5
def estimar_homografia(m, mp):
    """Estima H (h33 = 1) por mínimos cuadrados.
    m, mp: N x 2 puntos correspondientes (N >= 4) tales que mp ~ H m."""
    m = np.asarray(m, float)
    mp = np.asarray(mp, float)
    n = len(m)
    A = np.zeros((2 * n, 8))
    b = np.zeros(2 * n)
    # construcción de la matriz A y el vector b
    for i, ((x, y), (xp, yp)) in enumerate(zip(m, mp)):
        A[2 * i] = [x, y, 1, 0, 0, 0, -xp * x, -xp * y]
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -yp * x, -yp * y]
        b[2 * i] = xp
        b[2 * i + 1] = yp
    c = np.linalg.solve(A.T @ A, A.T @ b)       # c = (A'A)^-1 A' b
    
    # retornamos H con h33 = 1
    return np.append(c, 1).reshape(3, 3)


def warp_inverso(I, H, forma_salida):
    """Aplica H a la imagen I mapeando cada pixel destino hacia el origen
    (m = H^-1 m') con interpolación vecino más cercano."""
    h, w = forma_salida
    yy, xx = np.mgrid[0:h, 0:w]
    dest = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    src = np.linalg.inv(H) @ dest
    xs = np.round(src[0] / src[2]).astype(int)
    ys = np.round(src[1] / src[2]).astype(int)
    J = np.zeros(h * w, dtype=I.dtype)
    ok = (xs >= 0) & (xs < I.shape[1]) & (ys >= 0) & (ys < I.shape[0])
    J[ok] = I[ys[ok], xs[ok]]
    return J.reshape(h, w)


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    # 1. Intersección
    l1 = np.array([5, 4, -1])
    l2 = np.array([3, -2, 1])
    m, xy = interseccion(l1, l2)
    print("l1 x l2 =", m, "->  (x, y) =", xy)
    graficar_rectas([l1, l2], ["l1", "l2"], punto=xy)
    plt.show()

    # 2. Recta por dos puntos y verificación l.m = 0
    m1 = np.array([1, 1, 1.0])
    m2 = np.array([4, 3, 1.0])
    l = np.cross(m1, m2)
    print("l = m1 x m2 =", l, "  l.m1 =", l @ m1, "  l.m2 =", l @ m2)

    # 3. Los puntos transformados siguen sobre la recta transformada
    H = np.array([[1.2, 0.1, 5], [-0.2, 0.9, 3], [0.001, 0.002, 1]])
    
    # obtenemos los nuevos puntos y la nueva recta
    m1p, m2p = H @ m1, H @ m2
    lp = np.linalg.inv(H).T @ l                  # l' = H^-T l
    print("l'.m1' =", lp @ m1p, "  l'.m2' =", lp @ m2p)

    # generamos una ventana con dos gráficos, uno con los puntos y 
    # la recta original, y otro con los transformados

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5),
                                   num="Transformación de puntos y rectas")
    graficar_puntos_recta([m1, m2], l, ["m1", "m2"], "l",
                          "Original: l = m1 x m2", color="C0", ax=ax1)
    graficar_puntos_recta([m1p, m2p], lp, ["m1'", "m2'"], "l'",
                          "Transformado: m' = H m,  l' = H^-T l",
                          color="C3", ax=ax2)
    fig.tight_layout()
    plt.show()

    # 4. Proyección central entre planos paralelos (cambio de escala f2/f1)
    f1, f2 = 2.0, 3.0
    
    # contruimos la matriz H manualmente.
    Hc = np.diag([f2 / f1, f2 / f1, 1])
    print("H (planos paralelos) =\n", Hc)


    m1c, m2c = Hc @ m1, Hc @ m2
    lc = np.linalg.inv(Hc).T @ l                 # l' = H^-T l
    print("l'.m1' =", lc @ m1c, "  l'.m2' =", lc @ m2c)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5),
                                   num="Proyección entre planos paralelos")
    graficar_puntos_recta([m1, m2], l, ["m1", "m2"], "l",
                          f"Plano 1 (f1 = {f1:g})", color="C0", ax=ax1)
    graficar_puntos_recta([m1c, m2c], lc, ["m1'", "m2'"], "l'",
                          f"Plano 2 (f2 = {f2:g}):  escala f2/f1 = {f2 / f1:g}",
                          color="C2", ax=ax2)
    fig.tight_layout()
    plt.show()

    # 5. Estimación de H a partir de 4 correspondencias
    I = cv2.imread("data/cameraman.png", cv2.IMREAD_GRAYSCALE)
    esquinas = np.array([[0, 0], [255, 0], [255, 255], [0, 255]], float)
    destino = np.array([[40, 20], [230, 50], [250, 240], [10, 200]], float)
    
    # estimacion de la matriz de homografía H que mapea esquinas -> destino
    Hest = estimar_homografia(esquinas, destino)


    print("H estimada =\n", Hest)
    print("Error de reproyección:",
          np.abs(transformar_puntos(Hest, esquinas) - destino).max())

    J = warp_inverso(I, Hest, I.shape)
    plt.figure("Homografía", figsize=(9, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(I, cmap="gray")
    plt.plot(*np.vstack([esquinas, esquinas[:1]]).T, "r-o")
    plt.title("Original")
    plt.subplot(1, 2, 2)
    plt.imshow(J, cmap="gray")
    plt.plot(*np.vstack([destino, destino[:1]]).T, "g-o")
    plt.title("m' = H m")
    plt.show()

