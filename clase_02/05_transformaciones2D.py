"""
Clase 05 - Rotación de un punto 2D
Origen MATLAB: clases/clase_05/transformaciones2D.m  y  transformaciones_2d.m
(COPYRIGHT. Miguel Carrasco 06-09-2011 / 30-03-2012)

Se rota el punto homogéneo m = [5, 5, 1]^T de 1 a 360 grados en pasos de 10
mediante  m' = H(theta) m  con

        H = [[cos -sin 0],
             [sin  cos 0],
             [ 0    0  1]]
"""

import matplotlib.pyplot as plt
import numpy as np

def matriz(theta):
    """function [H, rad] = matriz(theta)"""
    rad = np.pi * theta / 180
    H = np.array([[np.cos(rad), -np.sin(rad), 0],
                  [np.sin(rad), np.cos(rad), 0],
                  [0, 0, 1]])
    return H, rad


def transformacion2D():
    m = np.array([5, 5, 1.0])
    plt.figure("Rotación 2D")
    plt.plot(m[0], m[1], "b+")
    plt.axis([-10, 10, -10, 10])
    plt.gca().set_aspect("equal")
    for ang in range(1, 361, 3):
        H, _ = matriz(ang)
        mp = H @ m
        plt.plot(mp[0], mp[1], "b.")
        plt.pause(0.02)               # getframe()
    plt.title("m' = H(theta) m")
    plt.show()


if __name__ == "__main__":
    transformacion2D()
