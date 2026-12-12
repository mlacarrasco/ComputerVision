"""
Clase 03 - Profundidad desde UNA imagen con Depth Anything V2
(y comparación con una profundidad de referencia RGB-D)

Documentación: https://huggingface.co/docs/transformers/en/model_doc/depth_anything_v2
Referencia: L. Yang et al., "Depth Anything V2", NeurIPS 2024.
Instalación:  pip install transformers   (los pesos se descargan solos)

CONEXIÓN CON VISIÓN ESTÉREO
---------------------------
En estéreo rectificado la profundidad sale de la disparidad:

        Z = f · B / d        (f: focal en píxeles, B: línea base, d: disparidad)

Con UNA sola imagen no hay disparidad ni línea base. Depth Anything V2 es una
red (encoder ViT + decoder DPT) entrenada con millones de imágenes que
"aprendió" las pistas monoculares: tamaño relativo, perspectiva, oclusiones,
texturas, sombras. Existen dos variantes:

  1) Relativa  (Depth-Anything-V2-Small-hf)
     Entrega algo proporcional a la DISPARIDAD (1/Z): valores altos = cerca.
     Es válida salvo escala y desplazamiento desconocidos:
            d_red ≈ s · (1/Z) + b
     Es la misma ambigüedad de estéreo cuando no se conoce B: sin una
     referencia externa no hay metros. Aquí s y b se ajustan con mínimos
     cuadrados usando la referencia, solo para poder compararla.

  2) Métrica   (Depth-Anything-V2-Metric-Indoor-Small-hf)
     Entrena además con datos de interiores con profundidad real y entrega
     Z directamente en METROS (la escala la "recuerda" de su entrenamiento).

  LECCIÓN (resultado de este script): en esta escena el modelo métrico
  sobrestima las distancias en un factor ~1.3 de forma casi constante. Si se
  corrige solo esa escala global, el error cae a un nivel similar al del
  modelo relativo. La red recupera bien la FORMA de la escena; la ESCALA
  absoluta desde una sola imagen sigue siendo ambigua, igual que en estéreo
  sin conocer B. Por eso en estéreo calibrado la escala sí es exacta.

EVALUACIÓN
----------
Se usa una imagen RGB-D de muestra de Open3D (Redwood): una escena de
interiores RENDERIZADA, con su mapa de profundidad (en milímetros) y la
calibración K de una cámara tipo PrimeSense / Kinect (fx = fy = 525 px).
Métricas estándar:
    AbsRel = media(|Z_pred - Z_real| / Z_real)       (menor es mejor)
    δ<1.25 = % de píxeles con max(Z_pred/Z_real, Z_real/Z_pred) < 1.25

DE PROFUNDIDAD A 3D (modelo pinhole, clase 02-03)
-------------------------------------------------
Con K conocida, cada píxel (u, v) con profundidad Z se retroproyecta:

        X = Z · K⁻¹ [u, v, 1]ᵀ   →   X = (u - cx)·Z/fx,  Y = (v - cy)·Z/fy

Así se obtiene una nube de puntos 3D a partir de una sola foto.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODELO_RELATIVO = "depth-anything/Depth-Anything-V2-Small-hf"
MODELO_METRICO = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


# ---------------------------------------------------------------------------
# 1) Datos: imagen en color, profundidad real y calibración K
# ---------------------------------------------------------------------------
def cargar_rgbd(i=0):
    datos = o3d.data.SampleRedwoodRGBDImages()          # se descarga la 1.ª vez
    rgb = Image.open(datos.color_paths[i]).convert("RGB")
    # PNG de 16 bits en milímetros -> metros (0 = sin medición)
    z_real = np.asarray(Image.open(datos.depth_paths[i]), dtype=np.float32) / 1000.0
    with open(datos.camera_intrinsic_path) as f:
        K = np.array(json.load(f)["intrinsic_matrix"]).reshape(3, 3).T  # guardada por columnas
    return rgb, z_real, K


# ---------------------------------------------------------------------------
# 2) Depth Anything V2 con Hugging Face transformers
# ---------------------------------------------------------------------------
@torch.no_grad()
def estimar_profundidad(rgb, nombre_modelo):
    procesador = AutoImageProcessor.from_pretrained(nombre_modelo)
    modelo = AutoModelForDepthEstimation.from_pretrained(nombre_modelo).to(device).eval()

    entrada = procesador(images=rgb, return_tensors="pt").to(device)  # redimensiona y normaliza
    salida = modelo(**entrada)
    # Vuelve al tamaño original de la imagen (alto, ancho)
    res = procesador.post_process_depth_estimation(salida, target_sizes=[(rgb.height, rgb.width)])
    return res[0]["predicted_depth"].cpu().numpy()


def alinear_disparidad(disp_red, z_real, valido):
    """Ajusta s y b en  1/Z ≈ s·d_red + b  (mínimos cuadrados) y devuelve Z."""
    A = np.column_stack([disp_red[valido], np.ones(valido.sum())])
    s, b = np.linalg.lstsq(A, 1.0 / z_real[valido], rcond=None)[0]
    inv_z = np.clip(s * disp_red + b, 1e-3, None)
    return 1.0 / inv_z, s, b


def metricas(z_pred, z_real, valido):
    p, r = z_pred[valido], z_real[valido]
    absrel = np.mean(np.abs(p - r) / r)
    delta1 = np.mean(np.maximum(p / r, r / p) < 1.25)
    return absrel, delta1


# ---------------------------------------------------------------------------
# 3) Retroproyección: profundidad + K -> nube de puntos 3D
# ---------------------------------------------------------------------------
def a_nube(z, rgb, K, paso=2):
    h, w = z.shape
    u, v = np.meshgrid(np.arange(0, w, paso), np.arange(0, h, paso))
    Z = z[v, u]
    ok = Z > 0
    X = (u - K[0, 2]) * Z / K[0, 0]
    Y = (v - K[1, 2]) * Z / K[1, 1]
    pts = np.column_stack([X[ok], Y[ok], Z[ok]])
    pts[:, 1:] *= -1          # Y hacia arriba y Z hacia la pantalla, para verla "de frente"
    nube = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    nube.colors = o3d.utility.Vector3dVector(np.asarray(rgb)[v, u][ok] / 255.0)
    return nube


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rgb, z_real, K = cargar_rgbd(0)
    valido = z_real > 0
    print(f"Dispositivo: {device}")
    print(f"Imagen {rgb.width}x{rgb.height}, fx = {K[0, 0]:.0f} px, "
          f"profundidad real entre {z_real[valido].min():.2f} y {z_real[valido].max():.2f} m\n")

    # Relativa: salida ~ disparidad, sin escala
    disp = estimar_profundidad(rgb, MODELO_RELATIVO)
    z_rel, s, b = alinear_disparidad(disp, z_real, valido)

    # Métrica: salida directa en metros
    z_met = estimar_profundidad(rgb, MODELO_METRICO)

    # Factor de escala global del modelo métrico respecto de la referencia
    r = np.median(z_met[valido] / z_real[valido])

    print(f"{'Modelo':<40}{'AbsRel':>8}{'δ<1.25':>9}")
    for nombre, z in [("Relativo (escala ajustada)", z_rel),
                      ("Métrico (sin ajuste)", z_met),
                      ("Métrico corrigiendo solo la escala", z_met / r)]:
        absrel, d1 = metricas(z, z_real, valido)
        print(f"{nombre:<40}{absrel:>8.3f}{d1:>9.1%}")
    print(f"\nAjuste del modelo relativo: 1/Z ≈ {s:.4f}·d + {b:.4f}")
    print(f"El modelo métrico estima distancias {r:.2f} veces mayores que la referencia:")
    print("la forma de la escena es correcta, pero la escala absoluta desde UNA")
    print("imagen es ambigua (depende de la cámara y de los datos de entrenamiento).")

    # --- Figura 2D ---
    vmin, vmax = np.percentile(z_real[valido], [2, 98])
    error = np.where(valido, np.abs(z_met - z_real), np.nan)
    paneles = [
        (np.asarray(rgb), "Imagen de entrada", None),
        (np.where(valido, z_real, np.nan), "Profundidad de referencia [m]", "turbo"),
        (disp, "Salida relativa (∝ disparidad)", "magma"),
        (z_met, "Profundidad métrica predicha [m]", "turbo"),
        (z_rel, "Relativa con escala ajustada [m]", "turbo"),
        (error, "Error absoluto del modelo métrico [m]", "inferno"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (img, titulo, cmap) in zip(axes.ravel(), paneles):
        if cmap is None:
            ax.imshow(img)
        else:
            lim = {} if cmap in ("magma", "inferno") else dict(vmin=vmin, vmax=vmax)
            fig.colorbar(ax.imshow(img, cmap=cmap, **lim), ax=ax, fraction=0.035)
        ax.set_title(titulo, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    # --- Vista 3D: nube real (izquierda) vs. nube predicha desde UNA foto (derecha) ---
    nube_real = a_nube(z_real, rgb, K)
    nube_pred = a_nube(z_met, rgb, K)
    nube_pred.translate([3.0, 0, 0])      # se desplaza 3 m a la derecha para verlas juntas
    print("\nOpen3D: izquierda = referencia, derecha = Depth Anything V2 (métrico)")
    o3d.visualization.draw_geometries([nube_real, nube_pred],
                                      window_name="Referencia RGB-D vs. Depth Anything V2",
                                      width=1200, height=700)
