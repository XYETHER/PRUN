import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

CFG = dict(W=[48, 64, 64], enc=[1, 2, 6], dec=[1, 2], scales=[1, 2, 4])


def prelu(x, s):
    return F.prelu(x, s.to(x.dtype))


class Layer(nn.Module):
    def __init__(self, ci, co, res=False, slope=0.1):
        super().__init__()
        self.conv = nn.Conv2d(ci, co, 3, padding=1)
        self.slope = nn.Parameter(torch.full((co,), slope))
        self.res = res

    def forward(self, x):
        y = self.conv(x)
        if not self.res:
            return prelu(y, self.slope)
        return prelu(y + 0.5 * x, self.slope)


class Stage(nn.Module):
    def __init__(self, ci, c, n):
        super().__init__()
        self.inp = Layer(ci, c)
        self.blocks = nn.ModuleList([Layer(c, c, True) for _ in range(n)])

    def forward(self, x):
        x = self.inp(x)
        for b in self.blocks:
            x = b(x)
        return x


class PRUN(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = dict(cfg or CFG)
        ws = self.cfg["W"]
        levels = len(ws)
        self.enc = nn.ModuleList([Stage(12 if i == 0 else ws[i - 1], ws[i], self.cfg["enc"][i]) for i in range(levels)])
        self.dec = nn.ModuleList([Stage(ws[i], ws[i], self.cfg["dec"][i]) for i in range(levels - 1)])
        self.proj = nn.ModuleList([nn.Conv2d(ws[i + 1], ws[i], 1) for i in range(levels - 1)])
        self.heads = nn.ModuleDict({str(k): nn.Conv2d(ws[0], 12 * k * k, 3, padding=1) for k in self.cfg["scales"]})
        for h in self.heads.values():
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)

    @property
    def mult(self):
        return 2 ** len(self.cfg["W"])

    def trunk(self, x):
        z = F.pixel_unshuffle(x, 2)
        skips = []
        levels = len(self.enc)
        for i, stage in enumerate(self.enc):
            z = stage(F.avg_pool2d(z, 2) if i else z)
            skips.append(z)
        for i in range(levels - 2, -1, -1):
            z = self.dec[i](skips[i] + F.interpolate(self.proj[i](z), scale_factor=2.0, mode="nearest"))
        return z

    def head(self, z, x, k):
        base = F.interpolate(x.float(), scale_factor=float(k), mode="nearest") if k > 1 else x.float()
        return F.pixel_shuffle(self.heads[str(k)](z), 2 * k).float() + base

    def forward(self, x, scales=None):
        h, w = x.shape[2:]
        m = self.mult
        p = F.pad(x, (0, -w % m, 0, -h % m), mode="replicate")
        z = self.trunk(p)
        one = isinstance(scales, int)
        out = {k: self.head(z, p, k)[:, :, :h * k, :w * k] for k in ([scales] if one else scales or self.cfg["scales"])}
        return out[scales] if one else out


def save(net, path, **meta):
    header = {"arch": "PRUN", "cfg": json.dumps(net.cfg)}
    header.update({k: str(v) for k, v in meta.items()})
    tensors = {k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}
    save_file(tensors, str(path), metadata=header)


def load(path, device="cpu"):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    cfg = json.loads(meta["cfg"]) if "cfg" in meta else CFG
    net = PRUN(cfg)
    state = load_file(str(path), device="cpu")
    net.load_state_dict(state)
    return net.eval().to(device)
