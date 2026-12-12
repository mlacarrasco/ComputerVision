"""
Escala como proyección (visualización 3D con Open3D)

Una imagen pequeña ubicada en el plano z = z1 se proyecta desde el
centro óptico C = (0, 0, 0) sobre el plano z = z2. Cada punto P de la
imagen pequeña viaja por el rayo C -> P hasta el plano lejano:

        P' = (z2 / z1) * P

Es decir, la imagen grande es la pequeña escalada por s = z2 / z1.
"""

from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

z1, z2 = 150, 450                      # distancia (en píxeles) de cada plano al centro

# 1) Imagen pequeña como nube de puntos en el plano z = z1
img = cv2.cvtColor(cv2.imread('data/elon.webp'), cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (150, 100))

h, w = img.shape[:2]  #extraemos la altura y el ancho de la imagen

# u y v son las coordenadas de cada píxel en la imagen (origen = esquina superior izquierda)
u, v = np.meshgrid(np.arange(w), np.arange(h))

#x e y son las coordenadas de cada píxel en el plano z = z1, centradas en el eje óptico 
x = u - w / 2  # centrar la imagen en el eje óptico
y = h / 2 - v  # centrar e invertir v (Y apunta hacia arriba)

P = np.column_stack([x.ravel(), y.ravel(), np.full(u.size, z1)])
colores = img.reshape(-1, 3) / 255.0

# PointCloud: nube de puntos de Open3D (aquí, la imagen en 3D).
# Vector3dVector: convierte un arreglo NumPy Nx3 al formato que exige
# Open3D (sus geometrías no aceptan arreglos NumPy directamente).
chica = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
# .colors: un color RGB en [0, 1] por punto, en el mismo orden que P.
chica.colors = o3d.utility.Vector3dVector(colores)

# 2) Proyección desde el centro óptico al plano z = z2
s = z2 / z1
# Misma construcción que la chica, pero con los puntos proyectados s * P;
# cada punto conserva el color del píxel original.
grande = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(s * P))
grande.colors = o3d.utility.Vector3dVector(colores)

# 3) Rayos desde el centro óptico pasando por las esquinas
esquinas = np.array([[x.min(), y.max(), z1], [x.max(), y.max(), z1],
                     [x.max(), y.min(), z1], [x.min(), y.min(), z1]])
pts = np.vstack([[0, 0, 0], s * esquinas])
# LineSet: conjunto de segmentos. Recibe:
#   - los vértices (Vector3dVector): pts[0] = centro, pts[1..4] = esquinas
#   - las líneas (Vector2iVector, pares de índices enteros):
#     [0,1],[0,2],[0,3],[0,4] -> un rayo del centro a cada esquina
rayos = o3d.geometry.LineSet(o3d.utility.Vector3dVector(pts),
                             o3d.utility.Vector2iVector([[0, i] for i in range(1, 5)]))
# paint_uniform_color: pinta toda la geometría de un color (rojo)
rayos.paint_uniform_color([1, 0, 0])

# TriangleMesh: malla de triángulos (superficies). create_sphere genera
# una esfera en el origen (0,0,0) que marca el centro óptico.
centro = o3d.geometry.TriangleMesh.create_sphere(radius=5)
centro.paint_uniform_color([1, 0, 0])
# create_coordinate_frame: ejes de referencia en el origen
# (X = rojo, Y = verde, Z = azul), de largo 50.
ejes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=50)

print(f"Escala s = z2/z1 = {s}")
# draw_geometries: abre una ventana interactiva con todas las geometrías
# de la lista y espera hasta que se cierre.
# Mouse: arrastrar = rotar, rueda = zoom, Shift+arrastrar = desplazar.
# Teclado: +/- = tamaño de los puntos, H = ayuda en la consola.
o3d.visualization.draw_geometries([chica, grande, rayos, centro, ejes],
                                  window_name="Imagen grande = proyección de la chica",
                                  width=1024, height=768)
