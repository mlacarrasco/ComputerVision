import torch, torch.nn as nn

class ViT(nn.Module):
    def __init__(self, img=224, P=16, D=768, L=12, heads=12, n_cls=1000):
        super().__init__()
        N = (img // P) ** 2                                    # 196 parches
        self.patch = nn.Conv2d(3, D, kernel_size=P, stride=P)  # x_p · E
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        self.pos = nn.Parameter(torch.zeros(1, N + 1, D))
        capa = nn.TransformerEncoderLayer(D, heads, 4 * D, activation="gelu",
                                          batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(capa, L)
        self.norm, self.head = nn.LayerNorm(D), nn.Linear(D, n_cls)

    def forward(self, x):                                      # (b, 3, 224, 224)
        z = self.patch(x).flatten(2).transpose(1, 2)           # (b, 196, 768)
        z = torch.cat([self.cls.expand(len(z), -1, -1), z], 1) + self.pos
        z = self.encoder(z)                                    # L bloques
        return self.head(self.norm(z[:, 0]))                   # token CLS

m = ViT()
print(sum(p.numel() for p in m.parameters())/1e6, m(torch.randn(2,3,224,224)).shape)
