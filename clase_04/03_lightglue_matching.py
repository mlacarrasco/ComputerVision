"""
Clase 04 - Matching con aprendizaje profundo: SuperPoint + LightGlue
(comparación con RootSIFT)

Referencias:
  - D. DeTone, T. Malisiewicz, A. Rabinovich, "SuperPoint: Self-Supervised
    Interest Point Detection and Description", CVPRW 2018.
  - P. Lindenberger, P.-E. Sarlin, M. Pollefeys, "LightGlue: Local Feature
    Matching at Light Speed", ICCV 2023.

Instalación:  pip install git+https://github.com/cvg/LightGlue.git
(los pesos de las redes se descargan solos la primera vez)

DE SIFT A LOS MÉTODOS APRENDIDOS
--------------------------------
En SIFT / RootSIFT todo está diseñado a mano: el detector (diferencia de
gaussianas), el descriptor (histogramas de gradientes) y el matching
(vecino más cercano + test de razón de Lowe). Cada punto se compara de forma
INDEPENDIENTE, sin mirar a sus vecinos.

SuperPoint + LightGlue reemplaza esas piezas por redes neuronales:

  1) SuperPoint (detector + descriptor)
     Una red convolucional procesa la imagen completa y entrega, en una
     sola pasada, un mapa de "probabilidad de punto clave" y un descriptor
     de 256 valores por punto. Se entrena de forma auto-supervisada:
     deforma imágenes con homografías aleatorias y aprende a encontrar los
     mismos puntos en ambas versiones (igual a como evaluamos aquí).

  2) LightGlue (matching)
     Un Transformer recibe los puntos y descriptores de AMBAS imágenes y
     los hace "conversar" mediante atención:
       - self-attention:  cada punto mira a los demás de su misma imagen
                          (contexto: la estructura de la escena)
       - cross-attention: cada punto mira a los de la otra imagen
                          (busca candidatos a correspondencia)
     Al final asigna los matches y una confianza para cada uno; los puntos
     sin pareja (ocluidos o fuera de la imagen) se descartan.
     Es "light" porque se detiene antes en pares fáciles (menos capas) y
     poda los puntos que claramente no tienen pareja.

  Diferencia clave: el test de Lowe decide cada match por separado;
  LightGlue decide usando el contexto global de ambas imágenes.

LIMITACIÓN IMPORTANTE: LA ROTACIÓN
----------------------------------
SuperPoint NO es invariante a la rotación: aprende lo que vio en su
entrenamiento (fotos casi siempre "derechas", con rotaciones pequeñas).
SIFT, en cambio, asigna a cada punto una orientación dominante y describe
el entorno relativo a ella, por lo que funciona con cualquier ángulo.
Medido sobre elon.webp, solo rotando (correctos tras RANSAC):

        ángulo     0°    30°    45°    60°    90°
        RootSIFT  366    231    204    207    224
        LightGlue 1306   814    753    219      0

Por eso, en el nivel "difícil" (60° + escala 0.5) LightGlue puede fallar
por completo mientras RootSIFT sigue funcionando. En cambio, frente a
cambios de escala (sin rotación) LightGlue siempre encuentra más matches.
Lección: un método aprendido es tan bueno como la variedad de sus datos
de entrenamiento.

EVALUACIÓN
----------
Mismo par de imágenes y misma medida que en 02_rootsift_matching.py:
la imagen 2 es la imagen 1 deformada con una homografía conocida H_real,
y un match es correcto si su error frente a H_real es menor a 3 píxeles.
Se prueban tres niveles de dificultad.
"""

import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd

import importlib
_rs = importlib.import_module("02_rootsift_matching")   # nombre con número: no sirve "import 02_..."
correctos, crear_par, hacer_matching, rootsift = _rs.correctos, _rs.crear_par, _rs.hacer_matching, _rs.rootsift

# Ejecutar en GPU de Apple (MPS) o NVIDIA (CUDA) si existe; si no, en CPU
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


# ---------------------------------------------------------------------------
# Métodos
# ---------------------------------------------------------------------------
def matching_rootsift(img1, img2):
    """RootSIFT + test de Lowe + RANSAC (ver 02_rootsift_matching.py)."""
    sift = cv2.SIFT_create()
    kp1, d1 = sift.detectAndCompute(img1, None)
    kp2, d2 = sift.detectAndCompute(img2, None)
    _, inliers, _ = hacer_matching(kp1, rootsift(d1), kp2, rootsift(d2))
    return kp1, kp2, inliers


# Las redes se crean una sola vez (.eval() = modo inferencia, sin entrenar)
superpoint = SuperPoint(max_num_keypoints=2048).eval().to(device)
lightglue = LightGlue(features="superpoint").eval().to(device)


def a_tensor(img):
    """Imagen en grises uint8 (H, W) -> tensor (1, H, W) en [0, 1]."""
    return torch.from_numpy(img).float()[None] / 255.0


@torch.no_grad()                      # inferencia: no se calculan gradientes
def matching_lightglue(img1, img2):
    """SuperPoint + LightGlue + RANSAC."""
    # 1) SuperPoint: puntos clave y descriptores de cada imagen
    f1 = superpoint.extract(a_tensor(img1).to(device))
    f2 = superpoint.extract(a_tensor(img2).to(device))

    # 2) LightGlue: recibe ambas imágenes a la vez y devuelve los matches
    m12 = lightglue({"image0": f1, "image1": f2})
    f1, f2, m12 = [rbd(x) for x in (f1, f2, m12)]   # quita la dimensión de lote

    pts1 = f1["keypoints"].cpu().numpy()
    pts2 = f2["keypoints"].cpu().numpy()
    pares = m12["matches"].cpu().numpy()            # (K, 2): índice en 1, índice en 2

    # Se pasa al formato de OpenCV para reutilizar RANSAC, la evaluación
    # y el dibujo del otro script
    kp1 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in pts1]
    kp2 = [cv2.KeyPoint(float(x), float(y), 1) for x, y in pts2]
    matches = [cv2.DMatch(int(i), int(j), 0) for i, j in pares]

    # 3) RANSAC (igual que con RootSIFT, para comparar en las mismas condiciones)
    if len(matches) < 4:
        return kp1, kp2, []
    p1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    p2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    _, mascara = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
    inliers = [m for m, ok in zip(matches, mascara.ravel()) if ok]
    return kp1, kp2, inliers


METODOS = {"RootSIFT": matching_rootsift,
           "SuperPoint+LightGlue": matching_lightglue}

NIVELES = {"fácil":   dict(angulo=30, escala=0.8, persp=0.0003),
           "medio":   dict(angulo=45, escala=0.6, persp=0.0006),
           "difícil": dict(angulo=60, escala=0.5, persp=0.0008)}


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"Dispositivo: {device}\n")
    # Ejecución de calentamiento: la primera pasada de una red es más lenta
    # (reserva memoria, compila kernels) y distorsionaría los tiempos.
    matching_lightglue(*crear_par()[:2])

    print(f"{'Nivel':<9}{'Método':<22}{'inliers':>8}{'correctos':>11}"
          f"{'precisión':>11}{'tiempo':>10}")
    fig, axes = plt.subplots(len(NIVELES), len(METODOS), figsize=(14, 11))
    for fila, (nivel, params) in enumerate(NIVELES.items()):
        img1, img2, H_real = crear_par(**params)
        for col, (nombre, metodo) in enumerate(METODOS.items()):
            t0 = time.perf_counter()
            kp1, kp2, inliers = metodo(img1, img2)
            dt = (time.perf_counter() - t0) * 1000
            ok = correctos(inliers, kp1, kp2, H_real)
            print(f"{nivel:<9}{nombre:<22}{len(inliers):>8}{ok:>11}"
                  f"{ok / max(len(inliers), 1):>11.1%}{dt:>8.0f}ms")

            # Se dibujan como máximo 80 matches, para que se distingan
            vis = cv2.drawMatches(img1, kp1, img2, kp2, inliers[:80], None,
                                  matchColor=(0, 255, 0),
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            ax = axes[fila, col]
            ax.imshow(vis)
            ax.set_title(f"{nombre} - {nivel}: {ok} correctos / {len(inliers)}",
                         fontsize=10)
            ax.axis("off")
        print()

    print("inliers   = matches que sobreviven a RANSAC")
    print("correctos = inliers cuyo error frente a H_real es < 3 px")
    print("tiempo    = detección + descripción + matching + RANSAC")
    print("\nOJO: SuperPoint no es invariante a la rotación; con rotaciones")
    print("grandes (nivel difícil) puede fallar, mientras RootSIFT no.")

    plt.tight_layout()
    plt.show()
