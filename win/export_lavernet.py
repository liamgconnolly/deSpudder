"""Export LaverNet (Zhao et al., "Lightweight All-in-one Video Restoration via Selective Propagation", TPAMI 2026; MIT,
Copyright 2026 XLearning Group) as one recurrent step to ONNX for OpenVINO at a fixed size, default 480x272:

    lavernet_<w>x<h>.onnx   rgb: float32 [1,3,h,w] RGB in [0, 1]; state: float32 [1,32,h/2,w/2], the last step's
                            state_out; reset: float32 [1,1,1,1], 1 on a stream's first frame (or a light change), else 0
                            -> out: [1,3,h,w] the restored frame; state_out: [1,32,h/2,w/2]

LaverNet is causal: each frame is one step on that frame and the carried state, no lookahead, no flow. It has no noise
input (it was trained on noise, blur, JPEG and video-compression mixtures, the TUD-Common checkpoint), so it has no
strength knob of its own. Only the TUD-Common checkpoint (32 features, ~0.36 M parameters) is released; there are no
tiny weights.

    python win\\export_lavernet.py [DEST] [--size WxH]   DEST defaults to <data>\\models (fetch_models.models_dir)

Downloads LaverNet_TUDCommon.pth (weights only, sha256-checked, loaded with weights_only) from the upstream repository
at a pinned commit; the architecture is restated below from its models/network_lavernet_release.py, so no downloaded
code runs. Exports, then checks onnxruntime fp32, streaming one step at a time, against the upstream whole-clip forward.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from fetch_models import fetch, models_dir, sha256  # noqa: E402

REPO = "https://raw.githubusercontent.com/XLearning-SCU/2026-TPAMI-LaverNet/2b04b9e72434e130275ce1f2ca5b83ba5a30f3f3"
WEIGHTS_SHA = "aab301be4bca69a2720c68451d2bdb9f922564b9fa62bbc28ad541f31b8eccce"  # pretrain_models/LaverNet_TUDCommon.pth
FEATS = 32


def conv(i: int, o: int, k: int, s: int = 1, groups: int = 1) -> nn.Conv2d:
    return nn.Conv2d(i, o, k, s, k // 2, groups=groups)


class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.act, self.dw_conv, self.proj = nn.GELU(), conv(c, c, 3, groups=c), conv(c, c, 1)

    def forward(self, x):
        return self.act(self.dw_conv(self.proj(x)) + x)


class DenseBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.rb1, self.rb2, self.rb3 = ResidualBlock(c), ResidualBlock(c), ResidualBlock(c)
        self.proj1, self.proj2, self.proj3 = conv(c, c, 1), conv(c, c, 1), conv(c, c, 1)
        self.dw1, self.conv = conv(c, c, 3, groups=c), conv(4 * c, c, 1)

    def forward(self, x):
        o1, r1 = self.rb1(x), self.proj1(x)
        o2, r2 = self.rb2(o1), self.proj2(o1)
        o3, r3 = self.rb3(o2), self.proj3(o2)
        return self.conv(torch.cat([self.dw1(o3), r3, r2, r1], 1)) + x


class DenseBlocks(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block1, self.block2, self.conv = DenseBlock(c), DenseBlock(c), conv(2 * c, c, 3)

    def forward(self, x):
        o1 = self.block1(x)
        return self.conv(torch.cat([o1, self.block2(o1)], 1))


class LayerNorm2d(nn.Module):
    """Upstream's LayerNorm2d forward (over channels), without its custom autograd Function, which ONNX cannot trace."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight, self.bias, self.eps = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c)), eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        return self.weight.view(1, -1, 1, 1) * (x - mu) / (var + self.eps).sqrt() + self.bias.view(1, -1, 1, 1)


class Attn(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        self.num_heads = heads
        self.t = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Sequential(conv(c, 3 * c, 1), conv(3 * c, 3 * c, 3, groups=3 * c))
        self.d_proj = nn.Sequential(conv(c, c, 1), conv(c, c, 3))
        self.proj = conv(c, c, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=1)
        q, k, v, d = (t.reshape(b, self.num_heads, c // self.num_heads, h * w) for t in (q, k, v, self.d_proj(x)))
        q, k, d = F.normalize(q, dim=-1), F.normalize(k, dim=-1), F.normalize(d, dim=-1)
        qd = (q @ d.transpose(-2, -1)) * self.t
        kd = (k @ d.transpose(-2, -1)) * self.t
        attn = (qd @ kd.transpose(-2, -1)).softmax(dim=-1)
        return self.proj((attn @ v).reshape(b, c, h, w))


class FFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj_1, self.proj_2 = conv(c, 2 * c, 1), conv(c, c, 1)

    def forward(self, x):
        x1, x2 = self.proj_1(x).chunk(2, dim=1)
        return self.proj_2(x1 * x2)


class AttnBlock(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm1, self.attn, self.norm2, self.ffn = LayerNorm2d(c), Attn(c, heads), LayerNorm2d(c), FFN(c)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class LEM(nn.Module):
    def __init__(self, c, attn=True):
        super().__init__()
        self.dense, self.attn = DenseBlocks(c), AttnBlock(c) if attn else nn.Identity()

    def forward(self, x):
        return self.attn(self.dense(x))


class SPM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.value_conv = nn.Sequential(conv(c, c, 1), nn.GELU(), conv(c, c, 1))
        self.gate_conv = nn.Sequential(conv(c, c, 3), nn.GELU(), conv(c, c, 3))

    def forward(self, f, prev):
        w = torch.sigmoid(self.gate_conv(f))
        return (1 - w) * prev + w * self.value_conv(f)


class LaverNet(nn.Module):
    def __init__(self, c=FEATS):
        super().__init__()
        self.feat_extract = nn.Sequential(conv(3, c, 3, 2), nn.GELU(), LEM(c), LEM(c, attn=False))
        self.fusion = nn.Sequential(conv(2 * c, c, 3), LEM(c), LEM(c), LEM(c))
        self.spm = SPM(c)
        self.upsample = nn.Sequential(conv(c, 4 * c, 3), nn.PixelShuffle(2), nn.GELU())
        self.conv_last = conv(c, 3, 3)

    def forward(self, x):
        """Upstream's whole-clip forward ([b, t, 3, h, w]), the reference the streaming step must match."""
        b, t, c, h, w = x.shape
        feats = self.feat_extract(x.reshape(-1, c, h, w)).reshape(b, t, -1, h // 2, w // 2)
        prop, outs = feats[:, 0], []
        for i in range(t):
            f = self.fusion(torch.cat([feats[:, i], prop], 1))
            prop = self.spm(f, prop)
            outs.append(self.conv_last(self.upsample(f)))
        return torch.stack(outs, 1)


class Step(nn.Module):
    """One frame of the forward above; the carried state in and out. reset = 1 starts the state from this frame's
    features, as upstream starts a clip."""

    def __init__(self, net: LaverNet):
        super().__init__()
        self.net = net

    def forward(self, rgb, state, reset):
        f = self.net.feat_extract(rgb)
        prev = reset * f + (1 - reset) * state
        fused = self.net.fusion(torch.cat([f, prev], 1))
        return self.net.conv_last(self.net.upsample(fused)), self.net.spm(fused, prev)


def main() -> int:
    args = list(sys.argv[1:])
    size = "480x272"
    if "--size" in args:
        i = args.index("--size")
        size = args[i + 1]
        del args[i : i + 2]
    sys.argv[1:] = args  # models_dir reads DEST from argv[1]
    w, h = (int(v) for v in size.split("x"))
    assert w % 4 == 0 and h % 4 == 0, "LaverNet halves once and upstream pads to 4: W and H must be multiples of 4"
    dest = models_dir()
    weights = dest / "weights" / "lavernet" / "LaverNet_TUDCommon.pth"
    if not fetch(weights, f"{REPO}/pretrain_models/LaverNet_TUDCommon.pth", WEIGHTS_SHA):
        return 1
    net = LaverNet()
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    sd = sd.get("model_state_dict", sd)
    net.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()}, strict=True)
    net.eval()
    print(f"parameters: {sum(p.numel() for p in net.parameters())}")
    step = Step(net).eval()

    import onnxruntime as ort

    out = dest / f"lavernet_{w}x{h}.onnx"
    names = ["rgb", "state", "reset"]
    ex = (torch.rand(1, 3, h, w), torch.zeros(1, FEATS, h // 2, w // 2), torch.ones(1, 1, 1, 1))
    torch.onnx.export(step, ex, out, input_names=names, output_names=["out", "state_out"], opset_version=17,
                      dynamo=False, external_data=False)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])

    # stream a clip one step at a time through onnxruntime, against the whole-clip torch forward; a smooth moving
    # pattern plus noise, so the gate and the attention see something like video (random noise alone saturates them)
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    clip = torch.stack([
        torch.stack([0.5 + 0.3 * torch.sin(6 * xx + 0.2 * t + k) * torch.cos(4 * yy - 0.1 * t) for k in range(3)])
        for t in range(6)
    ]).clamp(0, 1)
    clean = clip.unsqueeze(0)
    clip = (clean + torch.randn(clean.shape, generator=g) * 6 / 255).clamp(0, 1)
    with torch.inference_mode():
        ref = net(clip)[0].numpy()
    state = np.zeros((1, FEATS, h // 2, w // 2), np.float32)
    worst = 0.0
    for t in range(clip.shape[1]):
        o, state = sess.run(None, {"rgb": clip[:, t].numpy(), "state": state,
                                   "reset": np.full((1, 1, 1, 1), float(t == 0), np.float32)})
        worst = max(worst, float(np.abs(o[0] - ref[t]).max()))
    print(f"streaming onnxruntime vs whole-clip torch, {clip.shape[1]} frames: max abs error {worst:.2e}")
    err = lambda a: float(np.sqrt(((a - clean[0, -1].numpy()) ** 2).mean()) * 255)  # noqa: E731
    print(f"last frame vs the noise-free pattern, RMS codes: input {err(clip[0, -1].numpy()):.2f}, out {err(ref[-1]):.2f}")
    if worst > 1e-4:
        print("BAD export does not match torch")
        return 1
    print(f"OK  {sha256(out)}  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
