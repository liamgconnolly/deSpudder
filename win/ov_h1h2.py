"""Round 1 H1 and H2 on OpenVINO (plans/R1-PLAN.md).

    python win\\ov_h1h2.py h1 [--device NPU] [--nets yunet,svdlut,longpipe,palm,landmarks]
    python win\\ov_h1h2.py h2 --clip <take.nv12> --seconds 300 [--device NPU] [--nets ...]
    python win\\ov_h1h2.py h2 --clip <take.nv12> --seconds 120 --hands      (phase B: p99 from the hands' entry)
    python win\\ov_h1h2.py h2 --clip <rec> --seconds 300 --device CPU --no-pace --dump-inputs <dir>
        (the schedule and inputs the Rust harness replays: its JSON's per_frame lists the nets due on each frame)

H1, per net: cold compile (its cache dir deleted first) and the first inference after it, warm-cache compile and its
first inference, then 100 warm-up + 1000 timed runs back to back and 300 runs paced at the net's cadence: median and
p99 ms, EXECUTION_DEVICES, process CPU time / wall time.
H2: the recording replayed at its own timestamps (looped to --seconds). Each frame runs the nets due at upstream's
cadences (YuNet every 2nd frame, SVDLUT and Longpipe every frame, palm and landmarks as gestures.Tracker plans them)
from this one thread; the timed window is submit of the first request to the last result (queue wait included).
Decode and preprocessing of one loop of the take run before the clock starts; result decoding sits outside the
window. H2's CPU figure is process CPU time inside the timed windows / wall time. Frames submitted more than 5 ms
behind the recording's clock are counted. Exit 1 (and a top-level "failed" list in the JSON) when a requested net is
NOT RUN or does not compile. Numbers only go to <data>/results.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import benchwin  # noqa: F401  (before bench modules)
import cv2
import numpy as np
import openvino as ov

import camera_probe as cp
import gestures as G
import net_ref
from ovsession import CORE, compile_model, execution_devices, port_name

FILES = {
    "yunet": "yunet.onnx",
    "svdlut": "svdlut_ppr10k_c_backbone.onnx",
    "longpipe": "medium_matting_landscape.onnx",
    "palm": G.PALM_FILE,
    "landmarks": G.HAND_FILE,
}
PERIOD_S = {"yunet": 2 / 30, "svdlut": 1 / 30, "longpipe": 1 / 30, "palm": 0.5, "landmarks": 0.1}  # upstream cadences
FPS = 30


def stats(ms) -> dict:
    a = np.asarray(ms, np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "median": float(np.median(a)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def random_input(compiled, rng):
    port = compiled.inputs[0]
    shape = list(port.get_partial_shape().to_shape())
    scale = 255.0 if shape == [1, 3, 640, 640] else 1.0  # YuNet takes 0-255; the rest 0-1
    return rng.random(shape, dtype=np.float32) * scale


def high_res_timer() -> str:
    """Python 3.11+ sleeps with a high-resolution waitable timer on Windows; timeBeginPeriod(1) as well, recorded."""
    if sys.platform == "win32":
        import ctypes

        ok = ctypes.windll.winmm.timeBeginPeriod(1) == 0
        return f"python {sys.version.split()[0]}, timeBeginPeriod(1) {'ok' if ok else 'failed'}"
    return f"python {sys.version.split()[0]}"


def h1(args) -> dict:
    rng = np.random.default_rng(0)
    out = {"failed": []}
    for net in args.nets:
        model = benchwin.MODELS / FILES[net]
        if not model.exists():
            print(f"{net}: NOT RUN ({model} missing)")
            out[net] = {"error": "model missing"}
            out["failed"].append(net)
            continue
        cache = benchwin.DATA / "ov-cache" / f"{net}-{args.device}"
        shutil.rmtree(cache, ignore_errors=True)
        r = {}
        try:
            t = time.perf_counter()
            c = compile_model(model, args.device, cache)
            r["cold_compile_ms"] = (time.perf_counter() - t) * 1e3
        except Exception as e:  # a net that will not compile is a result, not a crash
            print(f"{net}: COMPILE FAILED on {args.device}: {e}")
            out[net] = {"error": f"compile failed: {e}"}
            out["failed"].append(net)
            continue
        x = random_input(c, rng)
        req = c.create_infer_request()
        t = time.perf_counter()
        req.infer({0: x})
        r["first_infer_cold_ms"] = (time.perf_counter() - t) * 1e3
        del req, c
        t = time.perf_counter()
        c = compile_model(model, args.device, cache)
        r["warm_cache_compile_ms"] = (time.perf_counter() - t) * 1e3
        r["execution_devices"] = execution_devices(c)
        req = c.create_infer_request()
        t = time.perf_counter()
        req.infer({0: x})
        r["first_infer_warm_ms"] = (time.perf_counter() - t) * 1e3
        for _ in range(100):
            req.infer({0: x})
        ms, c0, w0 = [], time.process_time(), time.perf_counter()
        for _ in range(1000):
            t = time.perf_counter_ns()
            req.infer({0: x})
            ms.append((time.perf_counter_ns() - t) / 1e6)
        r["back_to_back"] = stats(ms) | {"cpu_pct": 100 * (time.process_time() - c0) / (time.perf_counter() - w0)}
        period = PERIOD_S[net]
        ms, c0, w0 = [], time.process_time(), time.perf_counter()
        next_t = time.perf_counter()
        for _ in range(300):
            next_t += period
            t = time.perf_counter_ns()
            req.infer({0: x})
            ms.append((time.perf_counter_ns() - t) / 1e6)
            time.sleep(max(0.0, next_t - time.perf_counter()))
        r["paced"] = stats(ms) | {"period_ms": period * 1e3,
                                  "cpu_pct": 100 * (time.process_time() - c0) / (time.perf_counter() - w0)}
        out[net] = r
        print(f"{net:10s} {args.device}: cold {r['cold_compile_ms']:.0f} ms, back-to-back median "
              f"{r['back_to_back']['median']:.2f} p99 {r['back_to_back']['p99']:.2f}, paced median "
              f"{r['paced']['median']:.2f} p99 {r['paced']['p99']:.2f} ms  [{', '.join(r['execution_devices'])}]")
    return out


def decode_clip(clip: Path):
    """(timestamp ns, RGB uint8 1080p) per frame: a raw NV12 take (QPC arrival times) or bench's own ffmpeg decode."""
    if clip.suffix == ".nv12":
        for _, t, rgb in benchwin.take_frames(clip):
            yield t, rgb
        return
    times = G._video_times(clip)
    p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(clip), "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    try:
        for t in times:
            data = p.stdout.read(G.W * G.H * 3)
            if len(data) < G.W * G.H * 3:
                raise ValueError("truncated ffmpeg RGB frame (recording must be 1920x1080)")
            yield t, np.frombuffer(data, np.uint8).reshape(G.H, G.W, 3)
    finally:
        p.kill()
        p.stdout.close()
        p.wait()


def yunet_gray(rgb):
    """gestures.frames' detect_faces / camera_probe.yunet_outputs preprocessing: 640x360 luma, dark stretch."""
    gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (640, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray *= 255 / max(float(np.percentile(gray, 99.5)), 16.0)
    return np.minimum(gray, 255)


def yunet_pad(gray):
    x = np.zeros((1, 3, 640, 640), np.float32)
    x[0, :, :360] = gray
    return x


def prepare(clip: Path, nets) -> list:
    """One loop of the take, every net's input precomputed before the clock starts (review finding 9).
    Landmark crops depend on the tracker's results, so the frame's uint8 source is kept and cropped while running."""
    pre = []
    for t_clip, rgb in decode_clip(clip):
        f = rgb.astype(np.float32) / 255  # the decoded frame stands in for the pre-chain output (plan, H3 input)
        x = {"t": t_clip}
        if "yunet" in nets:  # stored as 640x360 luma (5x smaller); padded at submit time, outside the window
            x["yunet"] = yunet_gray(rgb)
        if "svdlut" in nets:
            x["svdlut"] = net_ref.analysis224(f).transpose(2, 0, 1)[None].copy()
        if "longpipe" in nets:
            lp = cv2.resize(f, (512, 320), interpolation=cv2.INTER_LINEAR)  # shortcut: timing only, not seg_eval's exact resize
            x["longpipe"] = lp.transpose(2, 0, 1)[None].copy()
        if "palm" in nets or "landmarks" in nets:
            src = G.source_u8(f)
            if "palm" in nets:
                x["palm"] = G.palm_input(src, G.letterbox_coeffs())
            if "landmarks" in nets:
                x["src"] = src  # shortcut: ~6 MB per frame in RAM (a 20 s take ~4 GB); stream from disk if RAM runs short
        pre.append(x)
    if not pre:
        raise ValueError(f"{clip}: a pass over the clip produced no frames")
    return pre


def h2(args) -> dict:
    failed = [n for n in args.nets if not (benchwin.MODELS / FILES[n]).exists()]
    for n in failed:
        print(f"{n}: NOT RUN (model missing)")
    cache = benchwin.DATA / "ov-cache"
    compiled = {}
    for n in args.nets:
        if n in failed:
            continue
        try:
            compiled[n] = compile_model(benchwin.MODELS / FILES[n], args.device, cache / f"{n}-{args.device}")
        except Exception as e:  # the plan's early stop: reported, the other nets still run
            print(f"{n}: COMPILE FAILED on {args.device}: {e}")
            failed.append(n)
    nets = list(compiled)
    reqs = {n: compiled[n].create_infer_request() for n in nets if n != "landmarks"}
    hand_reqs = [compiled["landmarks"].create_infer_request() for _ in range(2)] if "landmarks" in nets else []
    t = time.perf_counter()
    pre = prepare(args.clip, nets)
    print(f"inputs for {len(pre)} frames precomputed in {time.perf_counter() - t:.1f} s "
          f"({sum(a.nbytes for x in pre for a in x.values() if isinstance(a, np.ndarray)) / 2**30:.2f} GiB)")
    clip_len = pre[-1]["t"] + int(1e9 / FPS)
    tracker, faces = G.Tracker(10), []
    frames, late, win_cpu = [], [], 0.0
    end_ns = int(args.seconds * 1e9)
    w0, cpu0 = time.perf_counter(), time.process_time()
    start = time.perf_counter_ns() - pre[0]["t"]
    loop_ns = 0
    while True:
        for x in pre:
            t = loop_ns + x["t"]
            if t >= end_ns:
                break
            jobs = []  # (request, input, tag); built from precomputed inputs (copies only)
            if "yunet" in reqs and len(frames) % 2 == 0:
                jobs.append((reqs["yunet"], yunet_pad(x["yunet"]), "yunet"))
            for n in ("svdlut", "longpipe"):
                if n in reqs:
                    jobs.append((reqs[n], x[n], n))
            plan = tracker.plan(t) if ("palm" in reqs or hand_reqs) else None
            pc, crops = None, []
            if plan is not None:
                search, crops = plan
                if search and "palm" in reqs:
                    pc = G.letterbox_coeffs()
                    jobs.append((reqs["palm"], x["palm"][None].astype(np.float32) / 255, "palm"))
                for k, (_, coeff) in enumerate(crops[: len(hand_reqs)]):
                    jobs.append((hand_reqs[k], G.crop224(x["src"], coeff)[None].astype(np.float32) / 255, "landmarks"))
            if args.dump_inputs:  # one real input per net, for the Rust harness (ovbench h2)
                for _, xin, tag in jobs:
                    f_bin = args.dump_inputs / f"{tag}.bin"
                    if not f_bin.exists():
                        args.dump_inputs.mkdir(parents=True, exist_ok=True)
                        np.ascontiguousarray(xin, np.float32).tofile(f_bin)
            for req, xin, _ in jobs:  # copy inputs in before the window opens
                req.set_input_tensor(ov.Tensor(np.ascontiguousarray(xin, np.float32)))
            # Pace to the recording's own timestamps.
            delay = (start + t - time.perf_counter_ns()) / 1e9
            if delay > 0 and not args.no_pace:
                time.sleep(delay)
            c0, t0 = time.process_time(), time.perf_counter_ns()
            if not args.no_pace:
                late.append((t0 - start - t) / 1e6)
            for req, _, _ in jobs:
                req.start_async()
            for req, _, _ in jobs:
                req.wait()
            npu_ms = (time.perf_counter_ns() - t0) / 1e6
            win_cpu += time.process_time() - c0
            tags = [j[2] for j in jobs]
            frames.append({"t_ns": t, "npu_ms": npu_ms, "nets": tags, "tracks": None})
            # Decode results to keep the schedule real (outside the window).
            if "yunet" in tags:
                y = jobs[tags.index("yunet")][0]
                out = {port_name(p): np.array(y.get_tensor(p).data) for p in compiled["yunet"].outputs}
                faces = [fc[0] for fc in cp.decode_faces(out)[0]]
            if plan is not None:
                palms, obs = [], {}
                if "palm" in tags:
                    raw = [np.array(reqs["palm"].get_tensor(p).data) for p in compiled["palm"].outputs]
                    boxes = next(a for a in raw if a.size == 2016 * 18)
                    logits = next(a for a in raw if a.size == 2016)
                    palms = G.decode_palms(boxes, logits, pc)
                for k, (ident, coeff) in enumerate(crops[: len(hand_reqs)]):
                    raw = [np.array(hand_reqs[k].get_tensor(p).data) for p in compiled["landmarks"].outputs]
                    obs[ident] = G.decode_landmarks(raw[0], raw[1], coeff)
                tracker.update(t, palms, obs, faces)
            frames[-1]["tracks"] = len(tracker.tracks)  # after this frame's results: entry = the acquiring frame
        else:
            loop_ns += clip_len
            continue
        break
    wall = time.perf_counter() - w0
    loop_cpu = time.process_time() - cpu0  # whole loop incl. decode; process_time ticks ~15.6 ms on Windows, so per-window sums are coarse
    ms = [f["npu_ms"] for f in frames]
    n_late = int(sum(v > 5 for v in late))
    # CPU: process CPU time inside the timed windows only (no decode, preprocessing or result decoding) / wall time
    res = {"frames": len(frames), "cpu_pct_in_window": 100 * win_cpu / wall, "cpu_pct_loop": 100 * loop_cpu / wall, "all": stats(ms),
           "over_20ms": int(sum(m > 20 for m in ms)), "over_33ms": int(sum(m > 33 for m in ms)),
           "late_over_5ms": n_late if not args.no_pace else None, "late_ms": stats(late),
           "execution_devices": {n: execution_devices(c) for n, c in compiled.items()}, "failed": failed}
    if args.hands:
        entry = next((i for i, f in enumerate(frames) if f["tracks"]), None)
        after = frames[entry:] if entry is not None else []
        search = [f["npu_ms"] for f in after if "palm" in f["nets"]]
        res["hands_entry_frame"] = entry
        res["from_entry"] = stats([f["npu_ms"] for f in after])
        res["from_entry_with_palm_search"] = stats(search)  # acquisition and lost-track frames: count and max
    print(f"H2 {args.device} {','.join(nets)}: {len(frames)} frames, per-frame NPU time median "
          f"{res['all'].get('median', 0):.2f} p99 {res['all'].get('p99', 0):.2f} max {res['all'].get('max', 0):.2f} ms, "
          f"over 20 ms {res['over_20ms']} of {len(frames)}, over 33 ms {res['over_33ms']} of {len(frames)}, "
          f"CPU in the timed windows {res['cpu_pct_in_window']:.1f} % of one core (whole loop {res['cpu_pct_loop']:.1f} %)")
    print(f"  submitted more than 5 ms late: {'not paced' if args.no_pace else f'{n_late} of {len(frames)}'}")
    if args.hands:
        print(f"  from the hands' entry (frame {res['hands_entry_frame']}): {res['from_entry']}; "
              f"frames with a palm search: {res['from_entry_with_palm_search']}")
    res["per_frame"] = frames
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["h1", "h2"])
    ap.add_argument("--device", default="NPU")
    ap.add_argument("--nets", default="yunet,svdlut,longpipe,palm,landmarks")
    ap.add_argument("--clip", type=Path)
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--hands", action="store_true", help="phase B: report p99 from the frame the hands enter")
    ap.add_argument("--no-pace", action="store_true", help="run as fast as possible (schedule generation on CPU)")
    ap.add_argument("--dump-inputs", type=Path, help="save one real input per net here (<net>.bin, float32)")
    args = ap.parse_args()
    args.nets = args.nets.split(",")
    if args.dump_inputs:
        args.dump_inputs = benchwin.private(args.dump_inputs)
    if unknown := set(args.nets) - set(FILES):
        ap.error(f"unknown nets {unknown}")
    if args.mode == "h2" and not args.clip:
        ap.error("h2 needs --clip")
    meta = {"mode": args.mode, "device": args.device, "nets": args.nets, "timer": high_res_timer(),
            "openvino": __import__("openvino").__version__, "devices": CORE.available_devices,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.mode == "h2":
        meta |= {"clip": args.clip.name, "seconds": args.seconds, "hands": args.hands}
    res = (h1 if args.mode == "h1" else h2)(args)
    failed = res.pop("failed")  # requested nets NOT RUN or not compiled: the plan's early stop, exit 1
    out = benchwin.DATA / "results" / f"{args.mode}-{args.device}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(benchwin.redact(json.dumps(meta | {"failed": failed, "results": res}, indent=1)))
    print(f"wrote {out}")
    if failed:
        print(f"FAILED (not run or not compiled on {args.device}): {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
