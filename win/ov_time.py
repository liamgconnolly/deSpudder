"""Compile models on a device and time them, with each output checked against OpenVINO's CPU at f32 on the same inputs:

    python win\\ov_time.py MODEL [MODEL ...] [--device NPU] [--runs 200]

Inputs are seeded random: uint8 over 0..255, float over 0..1; a recurrent model (inputs `state` and `reset`, as
export_lavernet.py writes) is stepped five frames, its state carried, reset on the first, and compared on every step.
Prints per model: compile seconds, infer ms (median and 90th percentile, LATENCY hint, f16 off the CPU), and the
largest output difference from the CPU. Synthetic inputs only: no camera frames.
"""
import argparse
import time

import numpy as np
import openvino as ov


def feeds(model, rng):
    out = {}
    for i in model.inputs:
        name, shape = i.get_any_name(), list(i.get_shape())
        if name == "state":
            out[name] = np.zeros(shape, np.float32)
        elif name == "reset":
            out[name] = np.ones(shape, np.float32)
        elif i.get_element_type() == ov.Type.u8:
            out[name] = rng.integers(0, 256, shape, dtype=np.uint8)
        else:
            out[name] = rng.random(shape, dtype=np.float32)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--device", default="NPU")
    ap.add_argument("--runs", type=int, default=200)
    a = ap.parse_args()
    core = ov.Core()
    for path in a.models:
        t0 = time.perf_counter()
        hint = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32" if a.device == "CPU" else "f16"}
        dev = core.compile_model(path, a.device, hint)
        compile_s = time.perf_counter() - t0
        cpu = core.compile_model(path, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
        rng = np.random.default_rng(0)
        x = feeds(dev, rng)
        recurrent = "state" in x
        req, ref = dev.create_infer_request(), cpu.create_infer_request()
        worst, xr = 0.0, dict(x)
        for step in range(5 if recurrent else 1):
            got, want = req.infer(x), ref.infer(xr)
            outs = [o.get_any_name() for o in dev.outputs]
            for k, o in enumerate(dev.outputs):
                worst = max(worst, float(np.abs(got[o] - want[cpu.outputs[k]]).max()))
            if recurrent:
                nxt = feeds(dev, rng)
                x = {**nxt, "state": got[dev.output("state_out")], "reset": np.zeros_like(x["reset"])}
                xr = {**nxt, "state": want[cpu.output("state_out")], "reset": x["reset"]}
        ms = []
        for _ in range(a.runs):
            t = time.perf_counter()
            req.infer(x)
            ms.append((time.perf_counter() - t) * 1e3)
        ms = np.array(ms)
        print(f"{path}: {a.device} compile {compile_s:.1f} s, infer ms median {np.median(ms):.2f} p90 "
              f"{np.percentile(ms, 90):.2f} ({a.runs} runs); outputs {outs} vs CPU f32 max abs diff {worst:.3g}"
              + (" over 5 recurrent steps" if recurrent else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
