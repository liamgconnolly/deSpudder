"""Export the shipped SVDLUT backbone (ResNet-18 of PPR10K retoucher enhance_lut.SHIPPED_RETOUCHER, fc = Identity)
to ONNX for OpenVINO: input `x` float32 [1,3,224,224] (bench/net_ref.analysis224 of the pre-chain output, NCHW),
output `features` float32 [1,512]. Heads, EMA and the LUT stay on the host (net_ref.Svdlut, cv_npu::Svdlut).

    python win\\export_svdlut.py [DEST]      DEST defaults to <data>\\models: DESPUDDER_DATA, else %USERPROFILE%\\Projects\\deSpudder

Downloads the checkpoint (pinned sha256, as bench/setup.sh), exports, checks onnxruntime fp32 against torch on
random inputs, and prints the ONNX file's sha256.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import enhance_lut  # noqa: E402
from fetch_models import fetch, models_dir, sha256  # noqa: E402

SVD = "https://raw.githubusercontent.com/WontaeaeKim/SVDLUT/4759030/pretrained"
CKPT_SHA = {  # bench/setup.sh
    "a": "6ac8d5f016bd08dff45c89ae30e8996ccf07c699018241a0f04b8cec43359f42",
    "b": "5443c51b0f919c6192ae35317e6033c068273a60335c2906bc74905fd9f3bc23",
    "c": "c539b0a633479b178e829a95014d4b453c42d13ddb940fad3b49ad6e5e7f2d75",
}


def main() -> int:
    dest = models_dir()
    r = enhance_lut.SHIPPED_RETOUCHER
    ckpt = dest / "weights" / "svdlut" / f"ppr10K_{r}.pth"  # bench layout: CLEARVIDEO_WEIGHTS=<models>\\weights
    if not fetch(ckpt, f"{SVD}/ppr10K_{r}.pth", CKPT_SHA[r]):
        return 1
    net, size, dim = enhance_lut._svdlut_backbone("resnet")
    sd = enhance_lut._load(ckpt)
    net.load_state_dict({k.removeprefix("backbone.model."): v for k, v in sd.items() if k.startswith("backbone.")})
    net.eval()

    out = dest / f"svdlut_ppr10k_{r}_backbone.onnx"
    x = torch.rand(1, 3, size, size)
    torch.onnx.export(net, (x,), out, input_names=["x"], output_names=["features"], opset_version=17,
                      dynamo=False, external_data=False)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    # Pre-chain output is unclipped and can leave [0, 1] a little; test that range too.
    worst = 0.0
    g = torch.Generator().manual_seed(0)
    for _ in range(8):
        t = torch.rand(1, 3, size, size, generator=g) * 1.2 - 0.1
        with torch.inference_mode():
            ref = net(t).numpy()
        got = sess.run(None, {"x": t.numpy()})[0]
        assert got.shape == (1, dim), got.shape
        worst = max(worst, float(np.abs(got - ref).max() / (np.abs(ref).max() + 1e-12)))
    print(f"onnxruntime vs torch: worst max-abs error / max |feature| = {worst:.2e}")
    if worst > 1e-4:
        print("BAD export does not match torch")
        return 1
    print(f"OK  {sha256(out)}  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
