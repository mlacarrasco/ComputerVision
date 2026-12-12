"""
Clase 02 - Operaciones con MATLAB 
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def titulo(t):
    print("\n" + "=" * 60 + f"\n{t}\n" + "=" * 60)


# ---------------------------------------------------------------- vectores
titulo("Operaciones vectoriales")
a = np.arange(1, 6)            # >> a = 1:5
print("a = 1:5         ->", a)
a = np.arange(1, 7, 2)         # >> a = 1:2:6
print("a = 1:2:6       ->", a)
b = np.array([1, 2, 3])        # >> b = [1 2 3];
c = np.dot(a, b)               # >> c = dot(a,b)
print("dot(a,b)        ->", c)   # 22

a = np.arange(3, 6)            # >> a = 3:5
b = a.reshape(-1, 1)           # >> b = a'   (vector columna)
print("b = a'          ->\n", b)
print("dot(a,b)        ->", np.dot(a, b.ravel()))  # 50

a = np.arange(3, 7)            # >> a = 3:6
b = np.arange(1, 4)            # >> b = 1:3
try:
    np.dot(a, b)               # >> c = dot(a,b)  -> error de dimensiones
except ValueError as e:
    print("dot(3:6, 1:3)   -> ERROR:", e)

a = np.arange(3, 6)
b = np.arange(1, 4)
print("cross(a,b)      ->", np.cross(a, b))    # [2 -4 2]
print("a.*b            ->", a * b)             # [3 8 15]
print("a./b            ->", a / b)             # [3 2 1.667]
print("a.^b            ->", a ** b)            # [3 16 125]

print("linspace(3,6,4) ->", np.linspace(3, 6, 4))
print("linspace(3,6,5) ->", np.linspace(3, 6, 5))

# ---------------------------------------------------------------- matrices
titulo("Operaciones matriciales")
a = np.array([[1, 2, 3], [5, 6, 7], [8, 9, 3]])
b = np.array([1, 2, 3])
try:
    a @ b.reshape(1, 3)        # >> c = a*b   -> error (b es fila)
except ValueError as e:
    print("a*b             -> ERROR:", e)
print("a*b'            ->", a @ b)             # [14 38 35]

a = np.array([[1, 2, 3], [5, 6, 7], [8, 9, 3], [3, 5, 1]])
print("size(a)         ->", a.shape)           # (4, 3)
print("size(a,1)       ->", a.shape[0])        # 4
# indexación lineal (MATLAB, column-major, base 1)
af = a.ravel(order="F")
print("a(2:3)          ->", af[1:3])           # [5 8]
print("a(11:12)        ->", af[10:12])         # [3 1]

print("eye(3)          ->\n", np.eye(3))
print("rand(3)         ->\n", np.random.rand(3, 3))
print("rand(3,1)       ->\n", np.random.rand(3, 1))

a = np.random.rand(3, 3)
print("a               ->\n", a)
print("round(a)        ->\n", np.round(a))
print("fix(a)          ->\n", np.trunc(a))       # redondea hacia cero
print("a*100           ->\n", a * 100)
print("round(a*100)    ->\n", np.round(a * 100))
print("fix(a*100)      ->\n", np.trunc(a * 100))

b = np.round(np.random.rand(3, 3) * 255)
print("b = round(rand(3)*255) ->\n", b)
print("inv(b)          ->\n", np.linalg.inv(b))
c = np.linalg.inv(b)
print("inv(c)*c        ->\n", np.round(np.linalg.inv(c) @ c, 10))  # identidad

b = np.array([[44, 191, 88],
              [110, 45, 115],
              [27, 217, 85],
              [1, 3, 6]])
# >> c = reshape(b,3,4)   (MATLAB rellena por columnas)
c = np.reshape(b, (3, 4), order="F")
print("reshape(b,3,4)  ->\n", c)

# >> c = find(b<10)   -> índices lineales (base 1, column-major)
idx = np.flatnonzero((b < 10).ravel(order="F")) + 1
print("find(b<10)      ->", idx)               # [4 8 12]

# >> [i, j] = find(b<10)  -> fila, columna (base 1)
j, i = np.nonzero((b < 10).T)                  # recorrido por columnas
print("[i,j]=find(b<10)-> i =", i + 1, " j =", j + 1)
