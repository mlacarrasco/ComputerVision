"""
Arquitecturas encoder-decoder en visión, paso a paso (PyTorch).

Paso 1. Autoencoder: el encoder comprime la imagen y el decoder la reconstruye.
Paso 2. La misma red, otra salida: segmentar en vez de reconstruir.
Paso 3. Skip connections (U-Net mínimo): el decoder recupera detalle del encoder.
Paso 4. Encoder de transformer: la imagen se corta en parches y se procesa con atención.
Paso 5. Puente hacia DUSt3R: dos imágenes, encoder compartido y atención cruzada.

Datos: imágenes sintéticas de 32x32 con un círculo, para entrenar en CPU en segundos.
Cada paso abre una figura con los resultados intermedios (mapas de activación,
latente, predicciones, atención). Se muestran todas juntas al final.
Ejecutar:  python encoder_decoder_paso_a_paso.py
"""
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

#mirar demo en:  https://claude.ai/artifact/EEHVuDTQAT9KrUzMP9dxbt
#https://claude.ai/artifact/HfpSNZ3Tdq7Jj1kQWMb17t
# ----------------------------------------------------------------------------
# Datos sintéticos
# ----------------------------------------------------------------------------
def imagenes_sinteticas(n, size=32):
    """Imágenes en gris con un círculo de centro y radio aleatorios, más ruido.
    Devuelve (imagen, mascara) con forma (n, 1, size, size)."""
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    cx = torch.randint(8, size - 8, (n, 1, 1))
    cy = torch.randint(8, size - 8, (n, 1, 1))
    r = torch.randint(4, 9, (n, 1, 1))
    mascara = (((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2).float()
    imagen = 0.7 * mascara + 0.3 * torch.rand(n, size, size)
    return imagen.unsqueeze(1), mascara.unsqueeze(1)


def entrenar(modelo, x, y, perdida, pasos=300, lr=1e-2):
    """Bucle de entrenamiento mínimo con descenso de gradiente (Adam)."""
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    for paso in range(pasos):
        idx = torch.randint(0, len(x), (64,))          # mini-batch de 64 imágenes
        loss = perdida(modelo(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if paso % 100 == 0 or paso == pasos - 1:
            print(f"    paso {paso:3d}  pérdida = {loss.item():.4f}")
    return modelo


def iou(logits, mascara):
    """Intersección sobre unión entre la predicción (umbral 0) y la máscara real."""
    pred = (logits > 0).float()
    inter = (pred * mascara).sum()
    union = ((pred + mascara) > 0).float().sum()
    return (inter / union).item()


# ----------------------------------------------------------------------------
# Paso 1. Encoder y decoder convolucionales
# ----------------------------------------------------------------------------
class Encoder(nn.Module):
    """Reduce la resolución y aumenta los canales: 1x32x32 -> 32x8x8."""
    def __init__(self):
        super().__init__()
        self.capa1 = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU())   # 32 -> 16
        self.capa2 = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU())  # 16 -> 8

    def forward(self, x):
        return self.capa2(self.capa1(x))


class Decoder(nn.Module):
    """Hace lo inverso: 32x8x8 -> canales_salida x 32x32."""
    def __init__(self, canales_salida=1):
        super().__init__()
        self.capa1 = nn.Sequential(nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU())  # 8 -> 16
        self.capa2 = nn.ConvTranspose2d(16, canales_salida, 4, stride=2, padding=1)                 # 16 -> 32

    def forward(self, z):
        return self.capa2(self.capa1(z))


class EncoderDecoder(nn.Module):
    def __init__(self, canales_salida=1):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder(canales_salida)

    def forward(self, x):
        z = self.encoder(x)          # representación latente (el "cuello de botella")
        return self.decoder(z)       # salida densa: un valor por píxel


# ----------------------------------------------------------------------------
# Paso 3. U-Net mínimo: el decoder recibe también los mapas del encoder
# ----------------------------------------------------------------------------
#revisar arquitectura:https://claude.ai/artifact/HfpSNZ3Tdq7Jj1kQWMb17t
class UNetMini(nn.Module):
    def __init__(self, canales_salida=1):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU())    # 32 -> 16
        self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU())   # 16 -> 8
        self.dec1 = nn.Sequential(nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU())  # 8 -> 16
        # 16 canales del decoder + 16 del encoder (skip) = 32 canales de entrada
        self.dec2 = nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1)                    # 16 -> 32
        # 16 canales + 1 canal de la imagen original (skip) = 17
        self.salida = nn.Conv2d(17, canales_salida, 3, padding=1)

    def forward(self, x):
        e1 = self.enc1(x)                          # 16 x 16 x 16
        e2 = self.enc2(e1)                         # 32 x 8 x 8
        d1 = self.dec1(e2)                         # 16 x 16 x 16
        d2 = F.relu(self.dec2(torch.cat([d1, e1], dim=1)))   # skip: se concatena e1
        return self.salida(torch.cat([d2, x], dim=1))        # skip: se concatena la imagen


# ----------------------------------------------------------------------------
# Paso 4. Encoder de transformer (estilo ViT) con un decoder lineal simple
# ----------------------------------------------------------------------------
class ViTEncoderDecoder(nn.Module):
    def __init__(self, size=32, parche=4, dim=64, capas=2, canales_salida=1):
        super().__init__()
        self.parche = parche
        self.n = size // parche                                    # 8 x 8 = 64 parches
        # 1) Cada parche de 4x4 se convierte en un vector (token) de dimensión 64
        self.a_tokens = nn.Conv2d(1, dim, kernel_size=parche, stride=parche)
        # 2) Embedding de posición: dice a la red de dónde viene cada parche
        self.posicion = nn.Parameter(torch.zeros(1, self.n * self.n, dim))
        # 3) Encoder: bloques de autoatención (cada token mira a todos los demás)
        bloque = nn.TransformerEncoderLayer(dim, nhead=4, dim_feedforward=128, batch_first=True)
        self.encoder = nn.TransformerEncoder(bloque, num_layers=capas)
        # 4) Decoder: cada token vuelve a ser un parche de 4x4 píxeles
        self.a_pixeles = nn.Linear(dim, parche * parche * canales_salida)
        self.canales_salida = canales_salida

    def forward(self, x):
        b = x.shape[0]
        t = self.a_tokens(x).flatten(2).transpose(1, 2)   # (b, 64 tokens, 64 dim)
        t = self.encoder(t + self.posicion)               # atención entre parches
        p = self.a_pixeles(t)                              # (b, 64, 16 * canales)
        # Reordenar los parches en una imagen de 32x32
        p = p.view(b, self.n, self.n, self.canales_salida, self.parche, self.parche)
        p = p.permute(0, 3, 1, 4, 2, 5).reshape(b, self.canales_salida,
                                                  self.n * self.parche, self.n * self.parche)
        return p


# ----------------------------------------------------------------------------
# Paso 5. Puente hacia DUSt3R: dos vistas, encoder compartido, atención cruzada
# ----------------------------------------------------------------------------
class BloqueDecoderCruzado(nn.Module):
    """Autoatención en la propia vista, luego atención cruzada a la otra vista."""
    def __init__(self, dim=64):
        super().__init__()
        self.auto = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.cruzada = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, dim))
        self.n1, self.n2, self.n3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, propia, otra):
        h = self.n1(propia)
        propia = propia + self.auto(h, h, h)[0]
        propia = propia + self.cruzada(self.n2(propia), otra, otra)[0]   # query: propia; key/value: otra
        return propia + self.mlp(self.n3(propia))


class DosVistasMini(nn.Module):
    """Versión de juguete de DUSt3R: dos imágenes -> dos mapas 3D (x, y, z por píxel)."""
    def __init__(self, size=32, parche=4, dim=64):
        super().__init__()
        self.vit = ViTEncoderDecoder(size, parche, dim)       # se reutiliza su parte encoder
        self.dec1 = BloqueDecoderCruzado(dim)
        self.dec2 = BloqueDecoderCruzado(dim)
        self.cabeza = nn.Linear(dim, parche * parche * 3)     # 3 canales: X, Y, Z

    def codificar(self, x):
        t = self.vit.a_tokens(x).flatten(2).transpose(1, 2)
        return self.vit.encoder(t + self.vit.posicion)        # MISMOS pesos para las dos vistas

    def forward(self, img1, img2):
        t1, t2 = self.codificar(img1), self.codificar(img2)
        d1 = self.dec1(t1, t2)                                 # la vista 1 mira a la vista 2
        d2 = self.dec2(t2, t1)                                 # la vista 2 mira a la vista 1
        return self.cabeza(d1), self.cabeza(d2)                # (b, 64 parches, 4*4*3)


# ----------------------------------------------------------------------------
# Figuras de resultados intermedios
# ----------------------------------------------------------------------------
N_EJ = 3   # imágenes de ejemplo por figura


def grilla(columnas, titulo, cmap="gray"):
    """columnas: lista de (nombre, tensor (N_EJ, H, W)). Una fila por ejemplo."""
    fig, ax = plt.subplots(N_EJ, len(columnas), figsize=(1.8 * len(columnas), 1.9 * N_EJ),
                           squeeze=False)
    for j, (nombre, t) in enumerate(columnas):
        for i in range(N_EJ):
            ax[i, j].imshow(t[i].detach().numpy(), cmap=cmap)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        ax[0, j].set_title(nombre, fontsize=8)
    fig.suptitle(titulo)
    fig.tight_layout()


def mapas(nombre, t, k=3):
    """Los k canales MÁS ACTIVOS de un mapa (N, C, H, W) como columnas
    (con ReLU algunos canales quedan en cero: neuronas "muertas")."""
    h, w = t.shape[-2:]
    canales = t[:N_EJ].std(dim=(0, 2, 3)).argsort(descending=True)[:k].tolist()
    return [(f"{nombre}\ncanal {c} ({h}x{w})", t[:N_EJ, c]) for c in canales]


# ----------------------------------------------------------------------------
# Programa principal
# ----------------------------------------------------------------------------
def contar(modelo):
    return sum(p.numel() for p in modelo.parameters())


if __name__ == "__main__":
    x_train, m_train = imagenes_sinteticas(2000)
    x_test, m_test = imagenes_sinteticas(500)
    bce = nn.BCEWithLogitsLoss()
    x_ej, m_ej = x_test[:N_EJ], m_test[:N_EJ]

    grilla([("imagen 32x32", x_ej[:, 0]), ("máscara real", m_ej[:, 0])],
           "Datos: círculo + ruido, y la máscara que queremos segmentar")

    print("\nPASO 1 · Autoencoder: reconstruir la imagen")
    ae = EncoderDecoder(canales_salida=1)
    z = ae.encoder(x_train[:1])
    print(f"  entrada {tuple(x_train[:1].shape)} -> latente {tuple(z.shape)} -> salida {tuple(ae(x_train[:1]).shape)}")
    print(f"  parámetros: {contar(ae):,}")
    entrenar(ae, x_train, x_train, nn.MSELoss())
    with torch.no_grad():
        print(f"  error de reconstrucción en test (MSE): {F.mse_loss(ae(x_test), x_test).item():.4f}")
        a1 = ae.encoder.capa1(x_ej)          # 16 x 16 x 16
        lat = ae.encoder.capa2(a1)           # 32 x 8 x 8  (latente)
        grilla([("entrada", x_ej[:, 0])] + mapas("encoder capa1", a1) + mapas("latente", lat)
               + [("reconstrucción", ae(x_ej)[:, 0])],
               "Paso 1 · Autoencoder: la imagen se comprime a 32x8x8 y se reconstruye")

    print("\nPASO 2 · Misma arquitectura, otra tarea: segmentar el círculo")
    seg = EncoderDecoder(canales_salida=1)
    entrenar(seg, x_train, m_train, bce)
    with torch.no_grad():
        iou_seg = iou(seg(x_test), m_test)
    print(f"  IoU en test: {iou_seg:.3f}")
    with torch.no_grad():
        p_seg = torch.sigmoid(seg(x_ej))
        lat = seg.encoder(x_ej)
    grilla([("entrada", x_ej[:, 0])] + mapas("latente", lat)
           + [("probabilidad", p_seg[:, 0]), ("predicción > 0.5", (p_seg[:, 0] > 0.5).float()),
              ("máscara real", m_ej[:, 0])],
           f"Paso 2 · Misma arquitectura, salida = máscara   (IoU {iou_seg:.3f})")

    print("\nPASO 3 · U-Net mínimo: agregar skip connections")
    unet = UNetMini(canales_salida=1)
    print(f"  parámetros: {contar(unet):,}")
    entrenar(unet, x_train, m_train, bce)
    with torch.no_grad():
        iou_unet = iou(unet(x_test), m_test)
    print(f"  IoU en test: {iou_unet:.3f}   (sin skips: {iou_seg:.3f})")
    with torch.no_grad():
        e1 = unet.enc1(x_ej)
        e2 = unet.enc2(e1)
        d1 = unet.dec1(e2)
        d2 = F.relu(unet.dec2(torch.cat([d1, e1], dim=1)))
        p_unet = torch.sigmoid(unet(x_ej))
    grilla([("entrada", x_ej[:, 0])] + mapas("enc1 (skip)", e1, 2) + mapas("enc2", e2, 1)
           + mapas("dec1", d1, 1) + mapas("dec2", d2, 2)
           + [("sin skips", (p_seg[:, 0] > 0.5).float()), ("con skips", (p_unet[:, 0] > 0.5).float()),
              ("máscara real", m_ej[:, 0])],
           f"Paso 3 · U-Net: el decoder recibe el detalle del encoder   "
           f"(IoU {iou_seg:.3f} -> {iou_unet:.3f})")

    print("\nPASO 4 · Encoder de transformer con decoder lineal")
    vit = ViTEncoderDecoder(canales_salida=1)
    t = vit.a_tokens(x_train[:1]).flatten(2).transpose(1, 2)
    print(f"  imagen {tuple(x_train[:1].shape)} -> tokens {tuple(t.shape)} (64 parches de 4x4)")
    print(f"  parámetros: {contar(vit):,}")
    entrenar(vit, x_train, m_train, bce, lr=2e-3)
    with torch.no_grad():
        iou_vit = iou(vit(x_test), m_test)
        print(f"  IoU en test: {iou_vit:.3f}")

        # Atención de la última capa: ¿a qué parches mira el parche del centro del círculo?
        vit.eval()
        t = vit.a_tokens(x_ej).flatten(2).transpose(1, 2) + vit.posicion
        h = vit.encoder.layers[0](t)
        _, att = vit.encoder.layers[1].self_attn(h, h, h, need_weights=True)   # (N, 64, 64)
        centros = []
        for i in range(N_EJ):                      # parche que contiene el centro de masa del círculo
            yy, xx = torch.nonzero(m_ej[i, 0], as_tuple=True)
            centros.append(int(yy.float().mean()) // 4 * 8 + int(xx.float().mean()) // 4)
        att_mapa = torch.stack([att[i, centros[i]].view(8, 8) for i in range(N_EJ)])
        norma = h.norm(dim=-1).view(N_EJ, 8, 8)
        parches = x_ej[:, 0].clone()
        parches[:, ::4, :] = 1.0; parches[:, :, ::4] = 1.0          # dibuja la grilla de parches
        consulta = torch.zeros(N_EJ, 8, 8)
        for i in range(N_EJ):
            consulta[i].view(-1)[centros[i]] = 1.0
        grilla([("64 parches de 4x4", parches), ("token consulta", consulta),
                ("atención del token\n(última capa, 8x8)", att_mapa),
                ("norma de cada token\n(8x8)", norma),
                ("predicción", (torch.sigmoid(vit(x_ej))[:, 0] > 0.5).float()),
                ("máscara real", m_ej[:, 0])],
               f"Paso 4 · ViT: la imagen es una secuencia de 64 tokens   (IoU {iou_vit:.3f})",
               cmap="magma")

    print("\nPASO 5 · Dos vistas con atención cruzada (solo formas, sin entrenar)")
    dos = DosVistasMini()
    p1, p2 = dos(x_test[:2], x_test[2:4])
    print(f"  vista 1 {tuple(x_test[:2].shape)} y vista 2 -> salidas {tuple(p1.shape)} y {tuple(p2.shape)}")
    print("  cada salida: 64 parches x (4x4 píxeles x 3 coordenadas) = un pointmap de 32x32x3")

    # Atención cruzada: cada token de la vista 1 reparte su atención sobre la vista 2
    with torch.no_grad():
        dos.eval()
        v1, v2 = x_test[:N_EJ], x_test[N_EJ:2 * N_EJ]
        t1, t2 = dos.codificar(v1), dos.codificar(v2)
        h1 = t1 + dos.dec1.auto(dos.dec1.n1(t1), dos.dec1.n1(t1), dos.dec1.n1(t1))[0]
        _, cruz = dos.dec1.cruzada(dos.dec1.n2(h1), t2, t2, need_weights=True)   # (N, 64, 64)
        q = 27                                                      # un token cerca del centro
        consulta = torch.zeros(N_EJ, 8, 8); consulta[:, q // 8, q % 8] = 1
        pm1, _ = dos(v1, v2)
        pm1 = pm1.view(N_EJ, 8, 8, 3, 4, 4).permute(0, 3, 1, 4, 2, 5).reshape(N_EJ, 3, 32, 32)
    grilla([("vista 1", v1[:, 0]), ("token consulta\n(vista 1)", consulta), ("vista 2", v2[:, 0]),
            ("atención cruzada\nsobre vista 2", cruz[:, q].view(N_EJ, 8, 8)),
            ("pointmap X", pm1[:, 0]), ("pointmap Y", pm1[:, 1]), ("pointmap Z", pm1[:, 2])],
           "Paso 5 · Dos vistas SIN entrenar: la atención no sigue al círculo y el pointmap es ruido.\n"
           "Entrenado (DUSt3R), la atención se concentra en el punto correspondiente de la otra vista",
           cmap="magma")

    plt.show()
