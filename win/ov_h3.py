"""H3 agreement (plans/R1-PLAN.md): OpenVINO FP16 on --device (default NPU) against fp32 onnxruntime on the CPU, on
raw NV12 takes from `mftool record` (the decoded 1080p frame stands in for the pre-chain output; both sides get
identical float32 inputs). Bench and npu code is imported, never copied.

    python win\\ov_h3.py --faces b.nv12 0:600:3 --empty empty.nv12 0:20 --flicker a.nv12 10:40 [--device NPU]

Clips are paths or names under <data>/recordings; START:STOP[:STEP] picks source frames (flicker: consecutive).
The plan asks for 200 face frames (about 40 with a hand up), about 20 empty-room frames and a consecutive flicker set
(30 here); a set smaller than that gets "PASS (n < plan)", never a plain PASS. Palm and Landmarks are NOT RUN below
10 hand frames. Writes <data>/results/h3-<timestamp>.json (numbers only, with a top-level "failed" list) and prints a
PASS/FAIL table; exit 0 only if every line is a PASS ("PASS (n < plan)" included).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import benchwin  # first: stubs and data paths

import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

import camera_probe as cp  # noqa: E402
import enhance_lut  # noqa: E402
import gestures as G  # noqa: E402
import net_ref as O  # noqa: E402
import seg_eval as S  # noqa: E402
from ovsession import OVSession  # noqa: E402

PLAN = dict(faces=200, empty=20, flicker=30, hands=40)  # requested counts (plan H3; flicker: this script's choice)
HAND_FLOOR = 10  # fewer hand frames than this: Palm and Landmarks NOT RUN
FACE_FLOOR = 100  # face-set frames with a face (fp32), half the plan's 200: fewer and YuNet is NOT RUN
FILES = dict(yunet="yunet.onnx", longpipe="medium_matting_landscape.onnx", svdlut="svdlut_ppr10k_c_backbone.onnx",
             palm=G.PALM_FILE, hand=G.HAND_FILE)


WHY = {}  # net -> why it did not run (model missing, compile failed)


def sessions(name, device):
    """(fp32 CPU onnxruntime, OpenVINO on device), or None (reason in WHY) when the model is missing or won't compile."""
    p = benchwin.MODELS / FILES[name]
    if not p.exists():
        WHY[name] = "model file missing"
        return None
    try:
        return S.ort_session(p), OVSession(p, device)
    except Exception as e:  # a net that will not compile on the device is the plan's early stop: a NOT RUN line
        WHY[name] = f"compile failed on {device}: {e}"
        return None


def run(sess, x):
    return sess.run(None, {sess.get_inputs()[0].name: x})


def frames(spec, default):
    """(frames generator, requested count) for [clip, START:STOP[:STEP]]."""
    clip = Path(spec[0])
    clip = clip if clip.exists() else benchwin.RECORDINGS / clip
    if not clip.exists():
        sys.exit(f"clip not found: {spec[0]}")
    a, b, step = ([int(v) for v in (spec[1] if len(spec) > 1 else default).split(":")] + [1])[:3]
    if clip.suffix == ".nv12":  # raw NV12 take from `mftool record` (plan rev 11)
        n = min(b, benchwin.take_meta(clip)["frames"])
        return (img for _, _, img in benchwin.take_frames(clip, a, b, step)), len(range(a, n, step))
    return (img for i, img in S.stream_frames(clip, a, b) if (i - a) % step == 0), len(range(a, b, step))


def match(cost):
    """Hungarian pairing of a cost matrix -> the matched costs."""
    r, c = linear_sum_assignment(cost)
    return cost[r, c]


def faces360(sess, img):
    cp._yunet = lambda: sess  # camera_probe.yunet_outputs reads its session from _yunet(): point it at this side
    found, _ = cp.decode_faces(cp.yunet_outputs(O.gray_small(img)))
    # shortcut: corners from decode_faces' 1080p int box / 3 (<= 1/3 px off the float box), fine against a 2 px gate
    return np.array([[x, y, x + w, y + h] for (x, y, w, h), *_ in found], np.float64).reshape(-1, 4) * 640 / S.W


def palms(sess, inp, pc):
    raw = G.Oracle.infer(sess, inp)
    return G.decode_palms(next(a for a in raw if a.size == 2016 * 18), next(a for a in raw if a.size == 2016), pc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--faces", nargs="+", required=True, metavar="CLIP [RANGE]")
    ap.add_argument("--empty", nargs="+", required=True, metavar="CLIP [RANGE]")
    ap.add_argument("--flicker", nargs="+", required=True, metavar="CLIP [RANGE]", help="recording (a), consecutive")
    ap.add_argument("--device", default="NPU")
    a = ap.parse_args()
    if len(a.flicker) > 1 and len(a.flicker[1].split(":")) == 3 and a.flicker[1].split(":")[2] != "1":
        sys.exit("--flicker frames must be consecutive (no STEP)")
    nets = {k: sessions(k, a.device) for k in FILES}
    if nets["svdlut"] and not enhance_lut.SVDLUT_SHIPPED_CKPT.exists():
        nets["svdlut"] = None  # the heads need the checkpoint export_svdlut.py downloads
    lp, yn, sv, pm, hd = (nets[k] for k in ("longpipe", "yunet", "svdlut", "palm", "hand"))
    svd = (O.Svdlut(), O.Svdlut()) if sv else None  # fresh per side; EMA off (per-frame LUT): H3 frames are not consecutive (Planning, 2026-12-15)
    R = {k: [] for k in ("lp_iou", "lp_bf3", "lp_empty_cpu", "lp_empty_dev", "yn_agree", "yn_maxdiff", "sv_psnr",
                         "sv_feat_rel", "pm_agree", "pm_min_iou", "pm_n", "pm_unpaired", "hd_err")}
    sets, flick = {}, []
    for kind, default in (("faces", "0:200"), ("empty", "0:20"), ("flicker", "0:30")):
        gen, want = frames(getattr(a, kind), default)
        n = 0
        for img in gen:
            n += 1
            f32 = img.astype(np.float32) / 255
            if lp:
                lo = [run(s, S.prep("lp", img, 320, 512))[0][0, 0] for s in lp]
                if kind == "flicker":
                    flick.append((lo, f32))
                else:
                    Mc, Mn = (S.guided_up(x, f32) for x in lo)
                    Pc, Pn = Mc > .5, Mn > .5
                    if kind == "faces":  # as npu/longpipe.py quality: IoU and BF@3 of the device mask against fp32's
                        bc, bn = S.contour(Pc), S.contour(Pn)
                        R["lp_iou"].append(float((Pc & Pn).sum() / max((Pc | Pn).sum(), 1)))
                        R["lp_bf3"].append(S.boundary_f(bn, bc, S.dist_to(bn), S.dist_to(bc), (3,))[3])
                    else:
                        R["lp_empty_cpu"].append(float(Pc.mean() * 100))
                        R["lp_empty_dev"].append(float(Pn.mean() * 100))
            if kind == "flicker":
                continue
            if yn:
                fc, fn = (faces360(s, img) for s in yn)
                d = match(np.abs(fc[:, None] - fn[None]).max(-1)) if len(fc) and len(fn) else np.zeros(0)
                R["yn_agree"].append(len(fc) == len(fn) and bool((d <= 2).all()))
                R["yn_maxdiff"].append(float(d.max(initial=0)))
                R.setdefault("yn_face_frames", 0)
                R["yn_face_frames"] += kind == "faces" and len(fc) > 0
            if sv and kind == "faces":
                an = np.ascontiguousarray(O.analysis224(f32).transpose(2, 0, 1)[None])
                fc, fn = (run(s, an)[0].reshape(512) for s in sv)
                ref, dev = (m.apply(f32, m.params(f, ema=0.0)) for m, f in zip(svd, (fc, fn)))
                R["sv_psnr"].append(O.psnr(ref, dev))
                R["sv_feat_rel"].append(float(np.linalg.norm(fn - fc) / np.linalg.norm(fc)))
            if pm:
                pc = G.letterbox_coeffs(*img.shape[1::-1])
                inp = G.palm_input(img, pc)
                pcpu, pdev = (palms(s, inp, pc) for s in pm)
                ious = -match(-np.array([[G.iou(p.box, q.box) for q in pdev] for p in pcpu])) if pcpu and pdev else []
                R["pm_agree"].append(len(pcpu) == len(pdev) and bool(np.all(np.asarray(ious) >= .9)))
                R["pm_min_iou"].append(float(np.min(ious, initial=1)))
                R["pm_n"].append(len(pcpu))
                R["pm_unpaired"].append(abs(len(pcpu) - len(pdev)))
                for p in pcpu if hd else ():  # the CPU side's ROI for both, so the crop is identical
                    crop = G.crop224(img, G.roi_from_palm(p).coeffs())
                    lc, ln = (G.Oracle.infer(s, crop)[0].reshape(21, 3)[:, :2] for s in hd)
                    R["hd_err"].append(float(np.linalg.norm(lc - ln, axis=1).mean()))
        if n < 2:
            sys.exit(f"--{kind}: {n} frames decoded, need at least 2")
        sets[kind] = [n, want, PLAN[kind]]
    res = dict(device=a.device, sets=sets, **R)
    rows = []

    def row(name, ok, text, missing=None, short=False):
        """missing: why the net did not run (a NOT RUN line, never a pass). short: fewer frames than the plan asks."""
        v = "NOT RUN" if missing else ("PASS (n < plan)" if short else "PASS") if ok else "FAIL"
        rows.append((name, v, missing or text))
        res.setdefault("verdict", {})[name] = v

    nf, ne, nk = (f"{sets[k][0]} of {sets[k][2]} requested (range gave {sets[k][1]})"
                  for k in ("faces", "empty", "flicker"))
    sf, se, sk = (sets[k][0] < PLAN[k] for k in ("faces", "empty", "flicker"))
    gone = "model file missing"
    if lp:
        iou, bf = np.array(R["lp_iou"]), np.array(R["lp_bf3"])
        L = res["longpipe"] = dict(iou_mean=iou.mean(), iou_min=iou.min(), iou_p5=np.percentile(iou, 5),
                                   bf3_mean=bf.mean(), bf3_min=bf.min(), bf3_p5=np.percentile(bf, 5))
        row("Longpipe IoU", L["iou_mean"] >= .98, f"mean {L['iou_mean']:.4f} (min {L['iou_min']:.4f}, p5 "
            f"{L['iou_p5']:.4f}) >= 0.98, n {nf} face frames", short=sf)
        row("Longpipe BF@3", L["bf3_mean"] >= .95, f"mean {L['bf3_mean']:.4f} (min {L['bf3_min']:.4f}, p5 "
            f"{L['bf3_p5']:.4f}) >= 0.95, n {nf} face frames", short=sf)
        L["empty_dev"], L["empty_cpu"] = np.mean(R["lp_empty_dev"]), np.mean(R["lp_empty_cpu"])
        row("Longpipe empty room", L["empty_dev"] <= .5, f"fg {L['empty_dev']:.3f} % (fp32 {L['empty_cpu']:.3f} %) "
            f"<= 0.5 %, n {ne} frames", short=se)
        fl = [S.flicker_run(None, None, 0, len(flick), get=lambda i, k=k: S.guided_up(flick[i][0][k], flick[i][1]))
              ["band"] for k in (0, 1)]
        L.update(flicker_cpu=fl[0], flicker_dev=fl[1], flicker_ratio=fl[1] / max(fl[0], 1e-9))
        row("Longpipe flicker", L["flicker_ratio"] <= 1.10, f"ratio {L['flicker_ratio']:.3f} (fp32 {fl[0]:.3f}) "
            f"<= 1.10, n {nk} consecutive frames", short=sk)
    else:
        row("Longpipe", 0, "", WHY.get("longpipe", gone))
    n = len(R["yn_agree"])
    yf = R.get("yn_face_frames", 0)  # face-set frames where fp32 YuNet sees a face: agreement on no face is not a test
    row("YuNet", all(R["yn_agree"]), f"{sum(R['yn_agree'])} of {n} frames same faces within 2 px (max "
        f"{max(R['yn_maxdiff'], default=0):.2f} px), faces {nf} ({yf} with a face found), empty {ne}",
        WHY.get("yunet", gone) if not yn else f"fp32 found a face in {yf} face frames, under the floor of {FACE_FLOOR}"
        if yf < FACE_FLOOR else None, short=sf or se)
    row("SVDLUT", sv and min(R["sv_psnr"]) >= 40, sv and f"worst {min(R['sv_psnr']):.2f} dB >= 40 (feature rel err "
        f"max {max(R['sv_feat_rel']):.2e}), n {nf} face frames", None if sv else WHY.get("svdlut",
        "backbone ONNX or checkpoint missing"), short=sf)
    n, hf = len(R["pm_agree"]), sum(k > 0 for k in R["pm_n"])
    res["hand_frames"] = [hf, PLAN["hands"]]
    hands = f"{hf} of {n} frames with a hand (plan about {PLAN['hands']})"
    few = f"{hands}: under the floor of {HAND_FLOOR}"
    row("Palm", all(R["pm_agree"]), f"{sum(R['pm_agree'])} of {n} frames same palms (IoU >= 0.9, min "
        f"{min(R['pm_min_iou'], default=1):.3f}; new line, not upstream's; unpaired boxes {sum(R['pm_unpaired'])}); "
        f"{hands}", WHY.get("palm", gone) if not pm else few if hf < HAND_FLOOR else None, short=hf < PLAN["hands"])
    hm = float(np.mean(R["hd_err"])) if R["hd_err"] else 0.0
    row("Landmarks", hm <= 1, f"mean {hm:.3f} px at 224 <= 1 (max per hand {max(R['hd_err'], default=0):.3f}), "
        f"{len(R['hd_err'])} hands on {hands}",
        WHY.get("hand", gone) if not hd else WHY.get("palm", gone) if not pm else few if hf < HAND_FLOOR else None,
        short=hf < PLAN["hands"])

    res = {"failed": [name for name, v, _ in rows if v == "NOT RUN"]} | res
    out = benchwin.DATA / "results" / f"h3-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(benchwin.redact(json.dumps(res, default=float)))
    print(f"H3 {a.device} vs fp32 CPU   sets: faces {nf}, empty {ne}, flicker {nk}")
    for name, v, text in rows:
        print(f"{name:22s} {v:16s} {text}")
    print(f"-> {out}")
    return 0 if all(v.startswith("PASS") for _, v, _ in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
