"""
Clase 03 - Visión estéreo: disparidad y profundidad,  Z = f · B / d
(se recomienda verlo ANTES de depth_anything_v2.py)

1) DE DÓNDE SALE LA FÓRMULA (triángulos semejantes)
----------------------------------------------------
Dos cámaras iguales y rectificadas (ejes ópticos paralelos), separadas una
distancia B (línea base) a lo largo del eje X. Un punto P = (X, Y, Z) se
proyecta en cada imagen (coordenadas medidas desde el centro de la imagen):

        cámara izquierda (en X = 0):   x_izq = f · X / Z
        cámara derecha   (en X = B):   x_der = f · (X − B) / Z

La disparidad es la diferencia horizontal entre ambas proyecciones:

        d = x_izq − x_der = f · B / Z        →        Z = f · B / d

  - f [píxeles], B [metros], d [píxeles]  →  Z [metros]
  - Cerca → disparidad GRANDE;  lejos → disparidad PEQUEÑA;  infinito → d = 0
  - Como las cámaras están rectificadas, el punto aparece en la MISMA FILA en
    ambas imágenes: la línea epipolar es horizontal y la búsqueda es 1D.

2) EL ERROR CRECE CON EL CUADRADO DE LA DISTANCIA
-------------------------------------------------
Derivando Z = f·B/d respecto de d:

        |ΔZ| ≈ Z² / (f · B) · |Δd|

Un error de 1 píxel en la disparidad cuesta poco cerca y mucho lejos.
Para medir lejos con precisión hace falta más línea base B o más focal f.

3) QUÉ HACE ESTE SCRIPT
-----------------------
  a) Dibuja la geometría de las dos cámaras (vista superior).
  b) Toma una imagen con profundidad conocida (escena Redwood de Open3D,
     con K de una cámara tipo Kinect) y GENERA la imagen derecha que vería
     una segunda cámara desplazada B metros: cada píxel se corre d = f·B/Z.
  c) Calcula la disparidad solo a partir del par de imágenes con StereoSGBM
     (OpenCV), recupera Z = f·B/d y la compara con la profundidad real.
  d) Grafica Z(d) y el error ΔZ para distintas líneas base.

  OJO: el par generado es IDEAL (sin ruido, calibración perfecta, misma
  iluminación). Con cámaras reales el error de disparidad es mayor, sobre
  todo en zonas sin textura, reflejos y bordes. Los huecos que aparecen al
  generar la imagen derecha son, sobre todo, oclusiones: zonas que la cámara
  derecha ve y la izquierda no.
"""

import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image

B = 0.10                 # línea base [m] (10 cm, similar a una cámara estéreo comercial)


# ---------------------------------------------------------------------------
# Datos: imagen izquierda, profundidad real y calibración
# ---------------------------------------------------------------------------
def cargar_rgbd(i=0):
    datos = o3d.data.SampleRedwoodRGBDImages()
    izq = np.asarray(Image.open(datos.color_paths[i]).convert("RGB"))
    z = np.asarray(Image.open(datos.depth_paths[i]), dtype=np.float32) / 1000.0  # mm -> m
    with open(datos.camera_intrinsic_path) as f:
        K = np.array(json.load(f)["intrinsic_matrix"]).reshape(3, 3).T
    return izq, z, K


# ---------------------------------------------------------------------------
# a) Geometría: vista superior del par estéreo
# ---------------------------------------------------------------------------
def dibujar_geometria(f_vis=1.0, B_vis=3.0, P=(1.0, 6.0)):
    """Esquema con unidades arbitrarias para que se vea la construcción."""
    X, Z = P
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.set_title("Vista superior de un par estéreo rectificado")
    for cx, nombre, color in [(0, "izquierda", "tab:blue"), (B_vis, "derecha", "tab:orange")]:
        x_img = f_vis * (X - cx) / Z                          # proyección en su plano imagen
        ax.plot([cx - 0.8, cx + 0.8], [f_vis, f_vis], color=color, lw=3)   # plano imagen
        ax.plot([cx, X], [0, Z], color=color, lw=1, ls="--")               # rayo a P
        ax.plot(cx + x_img, f_vis, "o", color=color, ms=7)
        ax.plot(cx, 0, "^", color=color, ms=12)
        ax.text(cx, -0.45, f"cámara {nombre}", ha="center", color=color)
        ax.text(cx + x_img, f_vis + 0.25, f"x_{nombre[:3]}", ha="center", color=color)
        ax.plot([cx, cx], [0, Z], color="gray", lw=0.6, ls=":")            # eje óptico
    ax.plot(X, Z, "ko", ms=8)
    ax.text(X + 0.15, Z, "P = (X, Z)", va="center")
    ax.annotate("", xy=(B_vis, -0.9), xytext=(0, -0.9), arrowprops=dict(arrowstyle="<->"))
    ax.text(B_vis / 2, -1.2, "B (línea base)", ha="center")
    ax.annotate("", xy=(-1.1, f_vis), xytext=(-1.1, 0), arrowprops=dict(arrowstyle="<->"))
    ax.text(-1.25, f_vis / 2, "f", ha="right", va="center")
    ax.annotate("", xy=(B_vis + 1.4, Z), xytext=(B_vis + 1.4, 0), arrowprops=dict(arrowstyle="<->"))
    ax.text(B_vis + 1.55, Z / 2, "Z", va="center")
    ax.text(-1.4, Z + 0.7, "x_izq = f·X/Z     x_der = f·(X−B)/Z\n"
                           "d = x_izq − x_der = f·B/Z   ⇒   Z = f·B/d", fontsize=11,
            bbox=dict(fc="white", ec="0.7"))
    ax.set_xlim(-2, B_vis + 2)
    ax.set_ylim(-1.5, Z + 1.6)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------------------
# b) Generar la imagen derecha a partir de la izquierda y la profundidad
# ---------------------------------------------------------------------------
def generar_derecha(izq, z, f, B):
    """Cada píxel (u, v) de la izquierda aparece en (u − d, v) en la derecha.
    Si dos píxeles caen en el mismo lugar, gana el más cercano (mayor d)."""
    h, w = z.shape
    d = np.where(z > 0, f * B / np.maximum(z, 1e-6), 0.0)
    v, u = np.mgrid[0:h, 0:w]
    ur = np.round(u - d).astype(int)
    ok = (z > 0) & (ur >= 0)

    destino = (v * w + ur)[ok]
    orden = np.argsort(-d[ok])                     # primero los más cercanos
    destino, origen = destino[orden], np.flatnonzero(ok)[orden]
    destino, primero = np.unique(destino, return_index=True)   # el más cercano gana

    der = np.zeros_like(izq).reshape(-1, 3)
    der[destino] = izq.reshape(-1, 3)[origen[primero]]
    der = der.reshape(h, w, 3)

    # Huecos = zonas que la cámara derecha ve pero la izquierda no (oclusiones)
    huecos = np.ones((h, w), np.uint8)
    huecos.reshape(-1)[destino] = 0
    der = cv2.inpaint(der, huecos, 3, cv2.INPAINT_TELEA)
    return der, d, huecos


# ---------------------------------------------------------------------------
# c) Disparidad desde el par de imágenes (sin usar la profundidad)
# ---------------------------------------------------------------------------
def disparidad_sgbm(izq, der, max_disp=64, bloque=5):
    """Semi-Global Block Matching: para cada píxel busca en la MISMA FILA de la
    imagen derecha el bloque más parecido (búsqueda 1D gracias a la rectificación)."""
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=max_disp, blockSize=bloque,
        P1=8 * 3 * bloque ** 2, P2=32 * 3 * bloque ** 2,      # suavidad entre vecinos
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    gris_i = cv2.cvtColor(izq, cv2.COLOR_RGB2GRAY)
    gris_d = cv2.cvtColor(der, cv2.COLOR_RGB2GRAY)
    return sgbm.compute(gris_i, gris_d).astype(np.float32) / 16.0   # OpenCV entrega d·16


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    izq, z_real, K = cargar_rgbd(0)
    f = K[0, 0]
    print(f"f = {f:.0f} px,  B = {B * 100:.0f} cm,  f·B = {f * B:.1f} px·m\n")

    # Tabla: cuánto vale d y cuánto cuesta 1 px de error a cada distancia
    print(f"{'Z [m]':>6}{'d [px]':>9}{'ΔZ con 1 px de error':>24}")
    for Z in [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]:
        print(f"{Z:>6.1f}{f * B / Z:>9.1f}{Z ** 2 / (f * B) * 100:>20.1f} cm")

    # b) Par estéreo sintético y c) disparidad estimada
    der, d_real, huecos = generar_derecha(izq, z_real, f, B)
    d_est = disparidad_sgbm(izq, der)

    valido = (z_real > 0) & (d_est > 0)
    z_est = np.where(valido, f * B / np.maximum(d_est, 1e-6), np.nan)
    err_d = np.abs(d_est - d_real)[valido]
    absrel = np.mean(np.abs(z_est[valido] - z_real[valido]) / z_real[valido])
    print(f"\nStereoSGBM: disparidad válida en {valido.mean():.0%} de los píxeles")
    print(f"  error mediano de disparidad = {np.median(err_d):.2f} px")
    print(f"  AbsRel de la profundidad    = {absrel:.3f}")
    print("  OJO: el par es ideal (generado desde la profundidad real, sin ruido ni")
    print("  errores de calibración). Con cámaras reales el error es bastante mayor.")
    print("  Aun así sirve de referencia para comparar con depth_anything_v2.py.")

    # --- Figura 1: geometría ---
    dibujar_geometria()

    # --- Figura 2: el par estéreo ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fila = 300
    for ax, img, t in [(axes[0], izq, "Imagen izquierda"),
                       (axes[1], der, f"Imagen derecha generada (B = {B * 100:.0f} cm)")]:
        ax.imshow(img)
        ax.axhline(fila, color="yellow", lw=1)       # misma fila: línea epipolar
        ax.set_title(t)
        ax.axis("off")
    anaglifo = np.dstack([izq[..., 0], der[..., 1], der[..., 2]])  # rojo = izq, cian = der
    axes[2].imshow(anaglifo)
    axes[2].set_title("Anaglifo: lo cercano se separa más (mayor d)")
    axes[2].axis("off")
    plt.tight_layout()

    # --- Figura 3: disparidad y profundidad ---
    vmax_d = np.percentile(d_real[z_real > 0], 99)
    vmin_z, vmax_z = np.percentile(z_real[z_real > 0], [2, 98])
    paneles = [
        (np.where(z_real > 0, d_real, np.nan), "Disparidad real d = f·B/Z [px]", "magma", (0, vmax_d)),
        (np.where(d_est > 0, d_est, np.nan), "Disparidad estimada (StereoSGBM) [px]", "magma", (0, vmax_d)),
        (np.where(valido, np.abs(d_est - d_real), np.nan), "Error de disparidad [px]", "inferno", (0, 3)),
        (np.where(z_real > 0, z_real, np.nan), "Profundidad real [m]", "turbo", (vmin_z, vmax_z)),
        (z_est, "Profundidad estéreo Z = f·B/d [m]", "turbo", (vmin_z, vmax_z)),
        (huecos, "Huecos al generar la derecha (oclusiones)", "gray", (0, 1)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (img, t, cmap, (a, b)) in zip(axes.ravel(), paneles):
        fig.colorbar(ax.imshow(img, cmap=cmap, vmin=a, vmax=b), ax=ax, fraction=0.035)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    plt.tight_layout()

    # --- Figura 4: Z(d) y error en función de la distancia ---
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    d = np.linspace(1, 120, 400)
    Zs = np.linspace(0.3, 10, 400)
    for b_ in [0.05, 0.10, 0.20]:
        a1.plot(d, f * b_ / d, label=f"B = {b_ * 100:.0f} cm")
        a2.plot(Zs, Zs ** 2 / (f * b_) * 100, label=f"B = {b_ * 100:.0f} cm")
    a1.set(xlabel="disparidad d [px]", ylabel="profundidad Z [m]", ylim=(0, 10),
           title="Z = f·B/d: hipérbola (d pequeña → Z muy sensible)")
    a2.set(xlabel="profundidad Z [m]", ylabel="error ΔZ [cm] por 1 px de disparidad",
           title="ΔZ ≈ Z²/(f·B): el error crece con Z²")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend()
    plt.tight_layout()
    plt.show()
