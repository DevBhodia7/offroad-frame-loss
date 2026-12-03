"""Shared encoder + one of four temporal blocks + segmentation head."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def normalize(img):
    """img: (B,3,H,W) in [0,1]."""
    m = img.new_tensor(MEAN).view(1, 3, 1, 1)
    s = img.new_tensor(STD).view(1, 3, 1, 1)
    return (img - m) / s


class Encoder(nn.Module):
    """MobileNetV3-Small, dilated so the last stage stays at 1/16 resolution."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = torchvision.models.mobilenet_v3_small(weights=weights, dilated=True).features
        self.features.eval()
        with torch.no_grad():                       # find the last block at 1/8 resolution
            x = torch.zeros(1, 3, 128, 128)
            self.low_idx, self.low_ch = None, None
            for i, m in enumerate(self.features):
                x = m(x)
                if x.shape[-1] == 16:
                    self.low_idx, self.low_ch = i, x.shape[1]
            self.high_ch = x.shape[1]
        self.features.train()
        if self.low_idx is None:
            raise RuntimeError("could not find a 1/8-resolution feature map in the encoder")

    def forward(self, x):
        low = None
        for i, m in enumerate(self.features):
            x = m(x)
            if i == self.low_idx:
                low = x
        return low, x


# ---------------- temporal blocks: forward(x, dt, h, query) -> new h ----------------
# x: (N,D) features at each position, dt: (N,1) elapsed time, h: (N,D) state.
# query=True means "no frame arrived; what is the state after dt?" (time-aware blocks only).
class PerFrameCell(nn.Module):
    time_aware = False

    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, d), nn.ReLU())

    def forward(self, x, dt, h, query=False):
        return self.f(x)


class GRUPlain(nn.Module):
    time_aware = False

    def __init__(self, d):
        super().__init__()
        self.g = nn.GRUCell(d, d)

    def forward(self, x, dt, h, query=False):
        return self.g(x, h)


class GRUDt(nn.Module):
    """GRU with the elapsed time appended to its input (the time-aware baseline)."""
    time_aware = True

    def __init__(self, d):
        super().__init__()
        self.g = nn.GRUCell(d + 2, d)

    def forward(self, x, dt, h, query=False):
        flag = torch.full_like(dt, 1.0 if query else 0.0)
        return self.g(torch.cat([x, torch.log1p(dt), flag], 1), h)


class OwnCfC(nn.Module):
    """CfC cell, 'default' mode, written to match ncps.torch.CfCCell. Used only if ncps is not installed."""

    def __init__(self, in_dim, hid, units):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(in_dim + hid, units), nn.Tanh())
        self.ff1, self.ff2 = nn.Linear(units, hid), nn.Linear(units, hid)
        self.time_a, self.time_b = nn.Linear(units, hid), nn.Linear(units, hid)

    def forward(self, x, h, ts):
        z = self.backbone(torch.cat([x, h], 1))
        ff1, ff2 = torch.tanh(self.ff1(z)), torch.tanh(self.ff2(z))
        t = torch.sigmoid(self.time_a(z) * ts + self.time_b(z))
        return ff1 * (1.0 - t) + t * ff2


class CfCBlock(nn.Module):
    """Closed-form continuous-time cell; elapsed time enters through the cell's own time gate."""
    time_aware = True

    def __init__(self, d, impl="auto"):
        super().__init__()
        self.impl = "own"
        if impl in ("auto", "ncps"):
            try:
                from ncps.torch import CfCCell
                self.cell = CfCCell(d + 1, d, mode="default", backbone_units=d, backbone_layers=1)
                self.impl = "ncps"
            except ImportError:
                if impl == "ncps":
                    raise
        if self.impl == "own":
            self.cell = OwnCfC(d + 1, d, d)

    def forward(self, x, dt, h, query=False):
        flag = torch.full_like(dt, 1.0 if query else 0.0)
        out = self.cell(torch.cat([x, flag], 1), h, dt)
        return out[0] if isinstance(out, (tuple, list)) else out


def make_cell(kind, d, cfc_impl="auto"):
    if kind == "perframe":
        return PerFrameCell(d)
    if kind == "gru":
        return GRUPlain(d)
    if kind == "grudt":
        return GRUDt(d)
    if kind == "cfc":
        return CfCBlock(d, cfc_impl)
    raise ValueError(kind)


class Model(nn.Module):
    def __init__(self, kind, n_classes=6, dim=64, pretrained=True, freeze_encoder=False, cfc_impl="auto"):
        super().__init__()
        self.kind, self.dim, self.freeze_encoder = kind, dim, freeze_encoder
        self.enc = Encoder(pretrained)
        self.reduce = nn.Sequential(nn.Conv2d(self.enc.high_ch, dim, 1, bias=False), nn.BatchNorm2d(dim), nn.ReLU())
        self.cell = make_cell(kind, dim, cfc_impl)
        self.cls_high = nn.Conv2d(dim, n_classes, 1)
        self.cls_low = nn.Conv2d(self.enc.low_ch, n_classes, 1)
        if freeze_encoder:
            for p in list(self.enc.parameters()) + list(self.reduce.parameters()):
                p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:                      # keep batch-norm statistics fixed
            self.enc.eval()
            self.reduce.eval()
        return self

    def _encode(self, img):
        low, high = self.enc(img)
        return low, self.reduce(high)

    @staticmethod
    def _spread(dt, shape):
        b, hh, ww = shape
        return dt.float().view(b, 1, 1, 1).expand(b, hh, ww, 1).reshape(-1, 1)

    def observe(self, img, dt, state=None):
        """A frame arrived. img: normalised (B,3,H,W); dt: (B,) time since the previous processed frame."""
        if self.freeze_encoder:
            with torch.no_grad():
                low, xm = self._encode(img)
        else:
            low, xm = self._encode(img)
        b, d, hh, ww = xm.shape
        x = xm.permute(0, 2, 3, 1).reshape(-1, d)
        h = state["h"] if state is not None else x.new_zeros(x.shape[0], d)
        h = self.cell(x, self._spread(dt, (b, hh, ww)), h, query=False)
        state = {"h": h, "low": low, "shape": (b, hh, ww), "size": tuple(img.shape[-2:])}
        return self.decode(h, state), state

    def missing(self, dt, state, advance=True):
        """No frame arrived. Time-aware blocks may advance their state by dt; the others hold it."""
        h = state["h"]
        if advance and self.cell.time_aware:
            h = self.cell(torch.zeros_like(h), self._spread(dt, state["shape"]), h, query=True)
        return self.decode(h, state)

    def decode(self, h, state):
        b, hh, ww = state["shape"]
        hm = h.reshape(b, hh, ww, -1).permute(0, 3, 1, 2)
        y = F.interpolate(self.cls_high(hm), size=state["low"].shape[-2:], mode="bilinear", align_corners=False)
        y = y + self.cls_low(state["low"])
        return F.interpolate(y, size=state["size"], mode="bilinear", align_corners=False)


# ---------------- synthetic frame faults (Experiment 2) ----------------
def corrupt(img, kind, g):
    """img: (B,3,H,W) in [0,1]; g: CPU torch.Generator. Returns a degraded copy."""
    r = lambda: torch.rand(1, generator=g).item()
    if kind == "mix":
        kind = ("noise", "blur", "block", "glare")[int(r() * 4) % 4]
    b, c, h, w = img.shape
    if kind == "noise":                               # grainy
        return (img + 0.20 * torch.randn(img.shape, generator=g).to(img.device)).clamp(0, 1)
    if kind == "blur":                                # motion blur
        k = 21
        ker = img.new_full((c, 1, 1, k), 1.0 / k)
        return F.conv2d(img, ker, padding=(0, k // 2), groups=c)
    if kind == "block":                               # part of the lens covered
        out = img.clone()
        bh, bw = int(h * (0.5 + 0.3 * r())), int(w * (0.5 + 0.3 * r()))
        y0, x0 = int((h - bh) * r()), int((w - bw) * r())
        out[:, :, y0:y0 + bh, x0:x0 + bw] = 0.0
        return out
    if kind == "glare":                               # sun glare / over-exposure
        cy, cx = h * 0.4 * r(), w * (0.2 + 0.6 * r())
        yy = torch.arange(h, device=img.device).view(1, 1, h, 1).float()
        xx = torch.arange(w, device=img.device).view(1, 1, 1, w).float()
        blob = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (0.35 * w) ** 2))
        return (img * 1.6 + 0.9 * blob).clamp(0, 1)
    raise ValueError(kind)
