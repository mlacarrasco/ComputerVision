import os
import copy
import numpy as np
import open3d as o3d

def mostrar(src, tgt, T, titulo):
    """Muestra src transformada por T (amarillo) sobre tgt (azul)."""
    a, b = copy.deepcopy(src), copy.deepcopy(tgt)
    a.paint_uniform_color([1, 0.706, 0])
    b.paint_uniform_color([0, 0.651, 0.929])
    a.transform(T)
    o3d.visualization.draw_geometries([a, b], window_name=titulo,
                                      width=1024, height=768)

def prep(pcd, v):
    d = pcd.voxel_down_sample(v)
    d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2*v, max_nn=30))
    f = o3d.pipelines.registration.compute_fpfh_feature(
        d, o3d.geometry.KDTreeSearchParamHybrid(radius=5*v, max_nn=100))
    return d, f

def cargar(ruta):
    pcd = o3d.io.read_point_cloud(ruta)
    if pcd.is_empty():
        raise RuntimeError(f"La nube '{ruta}' está vacía o no se pudo leer.")
    return pcd

# Rutas relativas al script (no al directorio desde donde se ejecuta)
base = os.path.dirname(os.path.abspath(__file__))
ruta_a, ruta_b = os.path.join(base, "a.ply"), os.path.join(base, "b.ply")

if os.path.exists(ruta_a) and os.path.exists(ruta_b):
    src, tgt = cargar(ruta_a), cargar(ruta_b)
else:
    # Si no existen a.ply / b.ply, usar las nubes de demostración de Open3D
    print("a.ply / b.ply no encontrados: usando DemoICPPointClouds de Open3D")
    demo = o3d.data.DemoICPPointClouds()
    src, tgt = cargar(demo.paths[0]), cargar(demo.paths[1])

v = 0.05
s, fs = prep(src, v); t, ft = prep(tgt, v)

reg = o3d.pipelines.registration
glob = reg.registration_ransac_based_on_feature_matching(
    s, t, fs, ft, True, 1.5*v,
    reg.TransformationEstimationPointToPoint(False), 3,
    [reg.CorrespondenceCheckerBasedOnDistance(1.5*v)],
    reg.RANSACConvergenceCriteria(100000, 0.999))

fino = reg.registration_icp(s, t, 0.4*v, glob.transformation,
                            reg.TransformationEstimationPointToPlane())
print("RANSAC  -> fitness: %.3f, RMSE: %.4f" % (glob.fitness, glob.inlier_rmse))
print("ICP     -> fitness: %.3f, RMSE: %.4f" % (fino.fitness, fino.inlier_rmse))
print("Transformación final:\n", fino.transformation)

# Visualización (cerrar cada ventana para pasar a la siguiente)
mostrar(src, tgt, np.identity(4), "1) Sin alinear")
mostrar(src, tgt, glob.transformation, "2) Registro global (RANSAC + FPFH)")
mostrar(src, tgt, fino.transformation, "3) Refinamiento ICP punto-a-plano")
