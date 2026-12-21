"""
Clase 03 - Un ViT mínimo (ViT-B/16) que clasifica una imagen de verdad

La clase ViT tiene solo ~15 líneas y es la arquitectura completa de ViT-B/16.
Con pesos aleatorios su predicción no significa nada; por eso se le cargan los
pesos ya entrenados en ImageNet (google/vit-base-patch16-224) y se clasifica
cameraman.png, mostrando la forma de los datos en cada paso:

  imagen (1,3,224,224) -> parches (1,196,768) -> +CLS +pos (1,197,768)
        -> 12 bloques (1,197,768) -> token CLS (1,768) -> 1000 clases

Al final se compara con la MISMA red sin entrenar (pesos aleatorios).

Instalación: pip install torch huggingface_hub safetensors pillow matplotlib
(los pesos, ~350 MB, se descargan solos la primera vez)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

try:
    DATA = Path(__file__).resolve().parent.parent / "data"
except NameError:                      # código pegado en una celda (Colab)
    DATA = Path.cwd() / "data"
IMAGEN = DATA / "cameraman.png"
MODELO = "google/vit-base-patch16-224"


# ----------------------------------------------------------------------------
# 1. La arquitectura (igual a la de las láminas)
# ----------------------------------------------------------------------------
class ViT(nn.Module):
    def __init__(self, img=224, P=16, D=768, L=12, heads=12, n_cls=1000):
        super().__init__()
        N = (img // P) ** 2                                    # 196 parches
        self.patch = nn.Conv2d(3, D, kernel_size=P, stride=P)  # x_p · E
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        self.pos = nn.Parameter(torch.zeros(1, N + 1, D))
        capa = nn.TransformerEncoderLayer(D, heads, 4 * D, activation="gelu", layer_norm_eps=1e-12,
                                          batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(capa, L, enable_nested_tensor=False)
        self.norm, self.head = nn.LayerNorm(D, eps=1e-12), nn.Linear(D, n_cls)

    def forward(self, x, ver=False):                           # (b, 3, 224, 224)
        z = self.patch(x).flatten(2).transpose(1, 2)           # (b, 196, 768)
        if ver: print(f"  parches · E            {tuple(z.shape)}")
        z = torch.cat([self.cls.expand(len(z), -1, -1), z], 1) + self.pos
        if ver: print(f"  + CLS + posición       {tuple(z.shape)}")
        z = self.encoder(z)                                    # L bloques
        if ver: print(f"  12 bloques             {tuple(z.shape)}")
        if ver: print(f"  token CLS              {tuple(z[:, 0].shape)}")
        return self.head(self.norm(z[:, 0]))                   # token CLS


# ----------------------------------------------------------------------------
# 2. Copiar los pesos entrenados de Google a NUESTRA clase
#    (solo cambian los nombres; los números son los mismos)
# ----------------------------------------------------------------------------
def cargar_pesos(m):
    w = load_file(hf_hub_download(MODELO, "model.safetensors"))
    e = "vit.embeddings."
    m.patch.weight.data, m.patch.bias.data = w[e + "patch_embeddings.projection.weight"], w[e + "patch_embeddings.projection.bias"]
    m.cls.data, m.pos.data = w[e + "cls_token"], w[e + "position_embeddings"]
    for i, capa in enumerate(m.encoder.layers):
        b = f"vit.encoder.layer.{i}."
        a = b + "attention.attention."
        # PyTorch guarda Wq, Wk, Wv juntas en una sola matriz (3·768, 768)
        capa.self_attn.in_proj_weight.data = torch.cat([w[a + n + ".weight"] for n in ("query", "key", "value")])
        capa.self_attn.in_proj_bias.data = torch.cat([w[a + n + ".bias"] for n in ("query", "key", "value")])
        capa.self_attn.out_proj.weight.data = w[b + "attention.output.dense.weight"]   # W_O
        capa.self_attn.out_proj.bias.data = w[b + "attention.output.dense.bias"]
        capa.norm1.weight.data, capa.norm1.bias.data = w[b + "layernorm_before.weight"], w[b + "layernorm_before.bias"]
        capa.norm2.weight.data, capa.norm2.bias.data = w[b + "layernorm_after.weight"], w[b + "layernorm_after.bias"]
        capa.linear1.weight.data, capa.linear1.bias.data = w[b + "intermediate.dense.weight"], w[b + "intermediate.dense.bias"]  # MLP 768→3072
        capa.linear2.weight.data, capa.linear2.bias.data = w[b + "output.dense.weight"], w[b + "output.dense.bias"]              # MLP 3072→768
    m.norm.weight.data, m.norm.bias.data = w["vit.layernorm.weight"], w["vit.layernorm.bias"]
    m.head.weight.data, m.head.bias.data = w["classifier.weight"], w["classifier.bias"]
    return m


def top5(logits):
    p = logits.softmax(-1)[0]
    v, i = p.topk(5)
    return [(CLASES[int(k)], float(x)) for x, k in zip(v, i)]


# ----------------------------------------------------------------------------
# 3. Paso 0: imagen -> tensor   (224×224, valores de -1 a 1)
# ----------------------------------------------------------------------------
img = Image.open(IMAGEN).convert("RGB").resize((224, 224), Image.BILINEAR)
x = torch.tensor(np.asarray(img), dtype=torch.float32) / 255.0   # (224, 224, 3) en [0, 1]
x = (x - 0.5) / 0.5                                                # [-1, 1]
x = x.permute(2, 0, 1)[None]                                       # (1, 3, 224, 224)
CLASES = json.load(open(hf_hub_download(MODELO, "config.json")))["id2label"]
CLASES = {int(k): v for k, v in CLASES.items()}

# ----------------------------------------------------------------------------
# 4. Clasificar con la red ENTRENADA y con la misma red SIN entrenar
# ----------------------------------------------------------------------------
torch.manual_seed(0)
entrenada = cargar_pesos(ViT()).eval()
aleatoria = ViT().eval()
print(f"Parámetros: {sum(p.numel() for p in entrenada.parameters()) / 1e6:.1f} M")
print(f"\nRecorrido de {IMAGEN.name} por la red:")
print(f"  imagen                 {tuple(x.shape)}")
with torch.no_grad():
    logits = entrenada(x, ver=True)
    print(f"  cabeza (logits)        {tuple(logits.shape)}")
    logits_al = aleatoria(x)

res, res_al = top5(logits), top5(logits_al)
print("\nTop-5 con pesos ENTRENADOS:")
for c, p in res:
    print(f"  {p:6.1%}  {c.split(',')[0]}")
print("\nTop-5 con pesos ALEATORIOS (misma arquitectura, sin entrenar):")
for c, p in res_al:
    print(f"  {p:6.1%}  {c.split(',')[0]}")

# ----------------------------------------------------------------------------
# 5. Figura: imagen cortada en parches + predicciones
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained",
                       gridspec_kw=dict(width_ratios=[1, 1.2, 1.2]))
ax[0].imshow(img)
for k in range(1, 14):                                  # grilla 14×14 = 196 parches de 16×16
    ax[0].axhline(k * 16 - 0.5, color="w", lw=0.6); ax[0].axvline(k * 16 - 0.5, color="w", lw=0.6)
ax[0].set_title("Entrada: 224×224 → 14×14 = 196 parches")
ax[0].axis("off")
for a, r, titulo, color in [(ax[1], res, "Red entrenada (ImageNet)", "tab:green"),
                            (ax[2], res_al, "Misma red, pesos aleatorios", "tab:gray")]:
    nombres = [c.split(",")[0] for c, _ in r][::-1]
    probs = [p for _, p in r][::-1]
    a.barh(nombres, probs, color=color)
    a.set_xlim(0, 1.15); a.set_xlabel("probabilidad"); a.set_title(f"{titulo}: top-5")
    for y, p in enumerate(probs):
        a.text(p + 0.01, y, f"{p:.1%}", va="center")
plt.show()
