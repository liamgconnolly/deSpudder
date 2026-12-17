"""Export FastDVDnet's two denoising stages (Tassano et al. 2020, MIT; DN1 K5b, the fallback to BSVD) to ONNX for
OpenVINO at a fixed size, default 480x272 (the scale of the blotch DN1 measured; 270 rows padded to 272, as the net halves twice):

    fastdvdnet_s1_<w>x<h>.onnx   in0, in1, in2: float32 [1,3,h,w] RGB in [0, 1]; noise_map: float32 [1,1,h,w]
                                 (sigma / 255) -> out: [1,3,h,w], frames t-1, t, t+1 denoised as frame t
    fastdvdnet_s2_<w>x<h>.onnx   the same inputs, fed the three stage-1 outputs around t -> out

A frame's result needs stage 1 on three windows and stage 2 once; streaming, each new frame costs one stage-1 run (the
other two are the previous frames' outputs) plus one stage 2, and the output lags its input by 2 frames.

    python win\\export_fastdvdnet.py [DEST] [--size WxH]   DEST defaults to <data>\\models (fetch_models.models_dir)

Downloads model.pth (weights only, sha256-checked) from the upstream repository at a pinned commit; the architecture is
restated below from its models.py (MIT, Copyright 2024 Matias Tassano), so no downloaded code runs. Exports, and checks
onnxruntime fp32 against torch on random inputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from fetch_models import fetch, models_dir, sha256  # noqa: E402

REPO = "https://raw.githubusercontent.com/m-tassano/fastdvdnet/c8fdf6182a0340e89dd18f5df25b47337cbede6f"
WEIGHTS_SHA = "9d9d8413c33e3d9d961d07c530237befa1197610b9d60602ff42fd77975d2a17"  # model.pth at that commit


def cbr(i: int, o: int, **kw) -> list[nn.Module]:
    return [nn.Conv2d(i, o, 3, padding=1, bias=False, **kw), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]


class _Seq(nn.Module):
    def __init__(self, *layers: nn.Module):
        super().__init__()
        self.convblock = nn.Sequential(*layers)

    def forward(self, x):
        return self.convblock(x)


class DenBlock(nn.Module):
    """FastDVDnet's DenBlock (models.py: InputCvBlock, DownBlock, UpBlock, OutputCvBlock), module names kept so the
    upstream state dict loads."""

    def __init__(self):
        super().__init__()
        cv = lambda c: _Seq(*cbr(c, c), *cbr(c, c))  # noqa: E731  CvBlock
        self.inc = _Seq(*cbr(12, 90, groups=3), *cbr(90, 32))
        self.downc0 = _Seq(*cbr(32, 64, stride=2), cv(64))
        self.downc1 = _Seq(*cbr(64, 128, stride=2), cv(128))
        self.upc2 = _Seq(cv(128), nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.PixelShuffle(2))
        self.upc1 = _Seq(cv(64), nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.PixelShuffle(2))
        self.outc = _Seq(*cbr(32, 32), nn.Conv2d(32, 3, 3, padding=1, bias=False))

    def forward(self, in0, in1, in2, noise_map):
        x0 = self.inc(torch.cat((in0, noise_map, in1, noise_map, in2, noise_map), dim=1))
        x1 = self.downc0(x0)
        x2 = self.upc2(self.downc1(x1))
        x1 = self.upc1(x1 + x2)
        return in1 - self.outc(x0 + x1)


class FastDVDnet(nn.Module):
    def __init__(self):
        super().__init__()
        self.temp1, self.temp2 = DenBlock(), DenBlock()

    def forward(self, x, noise_map):
        f = [x[:, 3 * m : 3 * m + 3] for m in range(5)]
        s1 = [self.temp1(*f[i : i + 3], noise_map) for i in range(3)]
        return self.temp2(*s1, noise_map)


def main() -> int:
    args = [a for a in sys.argv[1:]]
    size = "480x272"
    if "--size" in args:
        i = args.index("--size")
        size = args[i + 1]
        del args[i : i + 2]
    sys.argv[1:] = args  # models_dir reads DEST from argv[1]
    w, h = (int(v) for v in size.split("x"))
    assert w % 4 == 0 and h % 4 == 0, "FastDVDnet halves twice: W and H must be multiples of 4"
    dest = models_dir()
    weights = dest / "weights" / "fastdvdnet" / "model.pth"
    if not fetch(weights, f"{REPO}/model.pth", WEIGHTS_SHA):
        return 1
    net = FastDVDnet()
    sd = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
    net.eval()

    import onnxruntime as ort

    names = ["in0", "in1", "in2", "noise_map"]
    g = torch.Generator().manual_seed(0)
    for stage, block in (("s1", net.temp1), ("s2", net.temp2)):
        out = dest / f"fastdvdnet_{stage}_{w}x{h}.onnx"
        ex = tuple(torch.rand(1, 3, h, w) for _ in range(3)) + (torch.full((1, 1, h, w), 10 / 255),)
        torch.onnx.export(block, ex, out, input_names=names, output_names=["out"], opset_version=17, dynamo=False,
                          external_data=False)
        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        worst = 0.0
        for _ in range(3):
            t = [torch.rand(1, 3, h, w, generator=g) for _ in range(3)] + [torch.rand(1, 1, h, w, generator=g) * 0.2]
            with torch.inference_mode():
                ref = block(*t).numpy()
            got = sess.run(None, dict(zip(names, (x.numpy() for x in t))))[0]
            worst = max(worst, float(np.abs(got - ref).max()))
        print(f"{stage}: onnxruntime vs torch max abs error {worst:.2e}")
        if worst > 1e-4:
            print("BAD export does not match torch")
            return 1
        print(f"OK  {sha256(out)}  {out}")

    # The whole net on one 5-frame window equals s2(s1, s1, s1): the streaming split computes the same thing.
    x = [torch.rand(1, 3, h, w, generator=g) for _ in range(5)]
    nm = torch.full((1, 1, h, w), 20 / 255)
    with torch.inference_mode():
        whole = net(torch.cat(x, 1), nm)
        s1 = [net.temp1(*x[i : i + 3], nm) for i in range(3)]
        split = net.temp2(*s1, nm)
    err = float((whole - split).abs().max())
    print(f"whole net vs streaming split: max abs error {err:.2e}")
    return 0 if err < 1e-5 else 1


if __name__ == "__main__":
    sys.exit(main())
