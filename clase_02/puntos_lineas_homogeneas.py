"""
Clase 03 - Puntos y líneas en coordenadas homogéneas
Fuente: clases/03_procesamiento_Imagenes.pdf (2a parte)

  * Un punto m = [x y 1] está en la recta l = [a b c]  <=>  m . l = 0
  * k*l representa la misma recta y k*m el mismo punto (k != 0)
  * Un punto homogéneo [x1 x2 x3] equivale a (x1/x3, x2/x3)
  * La intersección de dos rectas es  m = l1 x l2  (producto cruz)

Ejemplo de la clase:
      x + 2y = 8   ->  l1 = [1  2 -8]
      x - 2y = 0   ->  l2 = [1 -2  0]
      l1 x l2 = [-16 -8 -4]  ->  (x, y) = (4, 2)
"""

import matplotlib.pyplot as plt
import numpy as np

from vcutils import mostrar


def pertenece(m, l, tol=1e-9):
    """True si el punto homogéneo m está sobre la recta l."""
    return 'Si pertenece' if abs(np.dot(m, l)) < tol else 'No pertenece'


def interseccion(l1, l2):
    m = np.cross(l1, l2)
    return m, m[:2] / m[2]


def recta_por_dos_puntos(p, q):
    """La recta que pasa por dos puntos homogéneos es l = p x q."""
    return np.cross(p, q)


if __name__ == "__main__":

    #definimos las rectas
    l1 = np.array([1, 2, -8])
    l2 = np.array([1, -2, 0])

    #buscamos la interseccion y su punto
    m, (x, y) = interseccion(l1, l2)
    print("l1 x l2 =", m)                       # [-16 -8 -4]
    print(f"Intersección: x = {x:g}, y = {y:g}")  # 4, 2


    m_h = np.array([x, y, 1])
    print("m . l1 =", m_h @ l1, "  m . l2 =", m_h @ l2)

    # El mismo punto/recta escalado
    print("3*l1 contiene m?", pertenece(m_h, 3 * l1))
    print("2*m  sobre l1?  ", pertenece(2 * m_h, l1))
    print("[10 10 2] equivale a", np.array([10, 10, 2])[:2] / 2)

    # La recta que pasa por (0,4) y (4,2) es x + 2y - 8 = 0 (escalada)
    l = recta_por_dos_puntos(np.array([0, 4, 1]), np.array([4, 2, 1]))
    print("Recta por (0,4) y (4,2):", l, "-> normalizada", l / l[0])

    xs = np.linspace(-1, 9, 50)
    plt.figure("Intersección de rectas")
    plt.plot(xs, (8 - xs) / 2, label="x + 2y = 8")
    plt.plot(xs, xs / 2, label="x - 2y = 0")
    #plotamos el punto de intersección
    plt.scatter(x, y, c="r", s=90, label=f"m = ({x:g}, {y:g})",zorder=3)
    plt.axhline(0, color="k", lw=0.5)
    plt.axvline(0, color="k", lw=0.5)
    plt.legend()
    plt.grid(alpha=0.2)
    plt.axis("equal")
    plt.show()

#EOF