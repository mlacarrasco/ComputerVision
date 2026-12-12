"""
Clase 04 - Mejora de SIFT para matching: RootSIFT (y comparación con ORB)
Referencia: R. Arandjelović & A. Zisserman, "Three things everyone should
know to improve object retrieval", CVPR 2012.

IDEA
----
SIFT describe cada punto clave con un histograma de gradientes de 128
valores, y compara descriptores con la distancia euclidiana (L2).
Problema: en la distancia L2, las componentes grandes del histograma
dominan la comparación. Unas pocas orientaciones muy fuertes deciden el
resultado, y el resto de la información casi no influye.

Para comparar histogramas es mejor el kernel de Hellinger:

        H(x, y) = sum_i sqrt(x_i * y_i)        (x, y normalizados con L1)

RootSIFT consigue usar Hellinger SIN cambiar el algoritmo de matching:

        1) normalizar el descriptor con L1:   x <- x / sum(x)
        2) raíz cuadrada elemento a elemento: x <- sqrt(x)

Con esa transformación, la distancia euclidiana entre descriptores
RootSIFT equivale a comparar los SIFT originales con Hellinger. La raíz
"aplana" el histograma: reduce el peso de los valores grandes y da más
peso a los pequeños.
Costo: 2 líneas de código, sin reentrenar ni cambiar el detector.

ORB, COMO REFERENCIA
--------------------
ORB usa descriptores binarios (256 bits) que se comparan con la distancia
de Hamming. Es varias veces más rápido que SIFT, ideal en tiempo real
(p. ej. ORB-SLAM), pero pierde precisión con cambios grandes de escala.
Compromiso: velocidad (ORB) vs. robustez (SIFT / RootSIFT).

PIPELINE DE MATCHING (igual para todos los métodos)
-----------------------------------------------
    1) Detectar puntos clave y calcular descriptores (SIFT).
    2) [Solo RootSIFT] transformar los descriptores.
    3) Para cada descriptor, buscar sus 2 vecinos más cercanos (k-NN, k=2).
    4) Test de razón de Lowe: aceptar el match solo si
           d(1er vecino) < 0.75 * d(2do vecino)
       (si el mejor y el segundo se parecen mucho, el match es ambiguo).
    5) RANSAC con una homografía para descartar los matches inconsistentes.

EVALUACIÓN
----------
La segunda imagen se genera deformando la primera con una homografía
conocida H_real (rotación + escala + perspectiva + cambio de brillo).
Así sabemos exactamente dónde debería caer cada punto, y podemos contar
cuántos matches son realmente correctos (error < 3 píxeles).
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ---------------------------------------------------------------------------
# 1) Par de imágenes con transformación conocida
# ---------------------------------------------------------------------------
def crear_par(nombre="elon.webp", angulo=45, escala=0.6, persp=0.0006):
    """Prueba también con: angulo=30, escala=0.8 (fácil, ambos métodos
    andan bien) o angulo=60, escala=0.5 (difícil)."""
    img1 = cv2.imread(str(DATA_DIR / nombre), cv2.IMREAD_GRAYSCALE)
    h, w = img1.shape

    # Homografía real: rotación + escala (afín) y una componente de perspectiva
    R = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, escala)  # 2x3 (afín)
    H_real = np.vstack([R, [persp, 0.7 * persp, 1]])            # 3x3 (proyectiva)

    img2 = cv2.warpPerspective(img1, H_real, (w, h))
    # Cambio de iluminación: contraste x0.7 y brillo +40
    img2 = cv2.convertScaleAbs(img2, alpha=0.7, beta=40)
    return img1, img2, H_real


# ---------------------------------------------------------------------------
# 2) La mejora: SIFT -> RootSIFT
# ---------------------------------------------------------------------------
def rootsift(desc, eps=1e-7):
    """Convierte descriptores SIFT (Nx128) en RootSIFT."""
    desc = desc / (desc.sum(axis=1, keepdims=True) + eps)   # normalización L1
    return np.sqrt(desc).astype(np.float32)                 # raíz de Hellinger


# ---------------------------------------------------------------------------
# 3) Matching: k-NN + test de razón de Lowe + RANSAC
# ---------------------------------------------------------------------------
def hacer_matching(kp1, d1, kp2, d2, norma=cv2.NORM_L2, razon=0.75):
    """norma = NORM_L2 para SIFT/RootSIFT (descriptores reales) y
    NORM_HAMMING para ORB (descriptores binarios: cuenta bits distintos)."""
    bf = cv2.BFMatcher(norma)                         # fuerza bruta
    knn = bf.knnMatch(d1, d2, k=2)                    # 2 vecinos más cercanos
    buenos = [m for m, n in knn if m.distance < razon * n.distance]
    if len(buenos) < 4:                               # la homografía necesita 4
        return buenos, [], None

    # RANSAC: estima una homografía y marca qué matches son consistentes
    p1 = np.float32([kp1[m.queryIdx].pt for m in buenos])
    p2 = np.float32([kp2[m.trainIdx].pt for m in buenos])
    H_est, mascara = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
    inliers = [m for m, ok in zip(buenos, mascara.ravel()) if ok]
    return buenos, inliers, H_est


def correctos(matches, kp1, kp2, H_real, tol=3.0):
    """Cuenta los matches que respetan la homografía real (error < tol px)."""
    if not matches:
        return 0
    p1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    p2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    p1_real = cv2.perspectiveTransform(p1, H_real).reshape(-1, 2)
    return int((np.linalg.norm(p1_real - p2, axis=1) < tol).sum())


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    img1, img2, H_real = crear_par()

    # SIFT y RootSIFT usan los MISMOS puntos clave: solo cambia el descriptor.
    sift = cv2.SIFT_create()
    kp1, d1 = sift.detectAndCompute(img1, None)
    kp2, d2 = sift.detectAndCompute(img2, None)

    # ORB (Oriented FAST and Rotated BRIEF): detector FAST + descriptor binario
    # BRIEF de 256 bits. Mucho más rápido que SIFT, pero con una invariancia a
    # escala más limitada (pirámide de 8 niveles con factor 1.2).
    orb = cv2.ORB_create(nfeatures=2000)
    kp1_o, d1_o = orb.detectAndCompute(img1, None)
    kp2_o, d2_o = orb.detectAndCompute(img2, None)

    # nombre: (puntos clave 1, descriptores 1, puntos clave 2, descriptores 2, norma)
    metodos = {
        "SIFT":     (kp1, d1, kp2, d2, cv2.NORM_L2),
        "RootSIFT": (kp1, rootsift(d1), kp2, rootsift(d2), cv2.NORM_L2),
        "ORB":      (kp1_o, d1_o, kp2_o, d2_o, cv2.NORM_HAMMING),
    }

    print(f"{'Método':<10}{'puntos':>8}{'Lowe':>8}{'correctos':>11}{'precisión':>11}"
          f"{'RANSAC':>9}{'correctos':>11}")
    fig, axes = plt.subplots(len(metodos), 1, figsize=(10, 12))
    for ax, (nombre, (kp1, a, kp2, b, norma)) in zip(axes, metodos.items()):
        buenos, inliers, _ = hacer_matching(kp1, a, kp2, b, norma)
        ok_lowe = correctos(buenos, kp1, kp2, H_real)
        ok_ransac = correctos(inliers, kp1, kp2, H_real)
        print(f"{nombre:<10}{len(kp1):>8}{len(buenos):>8}{ok_lowe:>11}"
              f"{ok_lowe / max(len(buenos), 1):>11.1%}{len(inliers):>9}{ok_ransac:>11}")

        # Se dibujan solo los inliers de RANSAC (máximo 80, para que se vea)
        vis = cv2.drawMatches(img1, kp1, img2, kp2, inliers[:80], None,
                              matchColor=(0, 255, 0),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        ax.imshow(vis)
        ax.set_title(f"{nombre}: {len(inliers)} inliers tras RANSAC "
                     f"({ok_ransac} correctos)")
        ax.axis("off")

    print("\npuntos   = puntos clave detectados en la imagen 1")
    print("Lowe     = matches que pasan el test de razón (0.75)")
    print("correctos = matches cuyo error frente a H_real es < 3 px")
    print("RANSAC   = matches consistentes con la homografía estimada")

    plt.tight_layout()
    plt.show()
