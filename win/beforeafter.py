"""Before/after look at one webcam take (plans: orchestrator Q1-PLAN rev 1). A CPU stand-in for the real engine: it
shows the look of upstream's shipped chain (bench/chains.py SHIPPED_CHAIN, 14_maf: adaptive denoise | SVDLUT b | tone
anchor | face-only lift | shadow toe | sharpen, default look), not its speed or power.

    uv run --project win python win\\beforeafter.py <take.nv12 or name in $D\\recordings> [--start N] [--frames N] [--blur] [--no-face] [--no-svdlut] [--face N]
        [--model b|a|c|fivek] [--strength S] [--neutral] [--tonemap S [--tone-mid]] [--variant-only] [--windows START:COUNT[,START:COUNT...]]

Writes only to its own folder <data>\\results\\private\\<take>__<tag> (never committed, uploaded or shared; the tag is
the extra version's suffix or "base", -blur, -only for --variant-only and the frame range, so earlier runs are kept):
  beforeafter-<take>.mp4          left: the raw take, right: 14_maf
  beforeafter-<take>-blur.mp4     the same with background blur on (--blur; needs the segmentation model)
  beforeafter-<take>-noface.mp4   the same with the face-aimed step off (--no-face: the chain sees no face, so the
                                  face-only lift does nothing; SVDLUT, trained on portrait retouches, and the denoise
                                  still run scene-wide and can change skin)
  beforeafter-<take>-nosvdlut.mp4 the same without the SVDLUT colour stage (--no-svdlut; a diagnostic, not a tuned
                                  look: the later stages were tuned with SVDLUT in front); with both flags, one video
                                  beforeafter-<take>-noface-nosvdlut.mp4 with both off
  beforeafter-<take>-netc-s0.50-neutral.mp4  the same with the colour net changed: --model picks the SVDLUT checkpoint
                                  (PPR10K retoucher a, b or c, or fivek; b ships), --strength S blends
                                  raw + S*(net - raw), --neutral divides out the tint each frame's colour table gives a
                                  grey ramp; the suffix names only what differs from the shipped net, and these join
                                  the flags above in one video (not with --no-svdlut)
  beforeafter-<take>-face-1.mp4   the same with the look's face step at N (--face N, -2..2 without 0: the face lift's
                                  target 0.40 .. 0.55, default 0.45, and its largest gain; suffix -face+1 for positive steps); it joins the flags above in the one extra video
  beforeafter-<take>-tm0.30.mp4   the same with local tone mapping at strength S (--tonemap S, 0..1: chains.LocalTone
                                  before the colour net, which still predicts from the untoned frame); joins the flags
                                  above in the one extra video
  beforeafter-<take><suffix>-<frame>.png  3 stills per video (one per window when there are several), side by side
--variant-only skips the base chain (and --blur): raw against the extra version only. --windows renders only those
runs of frames, each from fresh chain state, joined in one video; the first 20 of each run but are not scored, and
the Lab summary is per window.
Prints numbers only (frames, s/frame, and per version a Lab summary against the raw take, on every 10th frame:
neutral-pixel b shift, coloured-pixel chroma ratio (with block-mean chroma and C/L ratios beside it), face hue shift in degrees (+ is towards yellow) and face L* change; each for the
whole chain and up to the colour net (denoise then net), so the net's tint shows apart from the later stages and
face lift; plus one line with the face lift's mean gain on the primary face, and one with the clipped share of the raw take and
of the output). Needs ffmpeg on PATH (or DESPUDDER_FFMPEG), and the SVDLUT checkpoint that
win\\export_svdlut.py fetches into <data>\\models\\weights.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchwin  # noqa: E402  (paths, private-folder guard; before any bench module)

os.environ.setdefault("CLEARVIDEO_WEIGHTS", str(benchwin.MODELS / "weights"))
import camera_probe as cp  # noqa: E402
import chains  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402


def encoder(path, w, h):
    """ffmpeg reading raw RGB frames on stdin, writing H.264 tagged BT.709 studio range (what Windows' players assume,
    so neither half shifts in colour). benchwin puts DESPUDDER_FFMPEG on PATH."""
    return subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                             "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
                             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
                             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


FIVEK_SHA = "d4db6c5db125c271c71592c629375da92e4d6c975dbc5b8d637a3c66091bb6b1"  # bench/setup.sh
NETS = {"a": "svdlut_ppr10k_a", "b": "svdlut_ppr10k_b", "c": "svdlut_ppr10k_c", "fivek": "svdlut_fivek"}
SHIPPED = "b"  # bench/enhance_lut.SHIPPED_RETOUCHER (checked in main)


def block_chroma(lab):
    """Sum over 16x16-pixel blocks (4x4 of the every-4th-pixel grid) of |block mean of (a*, b*)|."""
    h, w = lab.shape[0] // 4 * 4, lab.shape[1] // 4 * 4
    m = lab[:h, :w, 1:].reshape(h // 4, 4, w // 4, 4, 2).mean(axis=(1, 3))
    return np.hypot(m[..., 0], m[..., 1]).sum()


def lab_stats(raw, out, face):
    """Against the raw frame (every 4th pixel): neutral b shift (raw C* < 5, 20 < L* < 90) as sum and count, chroma
    of coloured pixels (raw C* > 15) out and raw sums, face hue shift (inner face box, raw C* > 8) sum and count, face
    L* change (inner face box) sum and count; then block-mean chroma (16x16 px means of a* and b*, then the magnitude) out
    and raw sums, and L* out and raw sums over the coloured pixels (for C/L: chroma over lightness). Per-pixel chroma
    counts noise in raw (block means average it out; C/L does not) and falls with darkening (C/L divides that out;
    block means do not). Real desaturation lowers both; block-mean low with C/L near 1 is darkening, the reverse is
    denoising."""
    r = cv2.cvtColor(raw[::4, ::4].astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    o = cv2.cvtColor(np.clip(out[::4, ::4], 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
    cr, co = np.hypot(r[..., 1], r[..., 2]), np.hypot(o[..., 1], o[..., 2])
    n = (cr < 5) & (r[..., 0] > 20) & (r[..., 0] < 90)
    c = cr > 15
    s = [float((o[..., 2] - r[..., 2])[n].sum()), float(n.sum()), float(co[c].sum()), float(cr[c].sum()), 0, 0, 0, 0]
    s += [float(block_chroma(o)), float(block_chroma(r)), float(o[..., 0][c].sum()), float(r[..., 0][c].sum())]
    if face is not None:
        fx, fy, fw, fh = face
        core = np.zeros(cr.shape, bool)
        core[(fy + fh // 5) // 4: (fy + 4 * fh // 5) // 4, (fx + fw // 5) // 4: (fx + 4 * fw // 5) // 4] = True
        f = core & (cr > 8)
        d = np.degrees(np.arctan2(o[..., 2], o[..., 1]) - np.arctan2(r[..., 2], r[..., 1]))
        s[4:8] = (float(((d[f] + 180) % 360 - 180).sum()), float(f.sum()), float((o[..., 0] - r[..., 0])[core].sum()),
                 float(core.sum()))
    return np.array(s)


LAB_N = 12  # lab_stats' length
WARMUP = 20  # --windows: frames each window runs before it is scored (temporal state settles)


class FaceProbe:
    """Wraps MafTone's FaceTone: the gain its face lift applied this frame, as the mean linear luma of the face core
    after over before (None without a face). `box` is set to the tracked face before each frame."""

    def __init__(self, tone):
        self.tone, self.box, self.gain = tone, None, None

    def __call__(self, x, ctx):
        y = self.tone(x, ctx)
        self.gain = None
        if self.box is not None:
            fx, fy, fw, fh = self.box
            sl = np.s_[fy + fh // 5: fy + 4 * fh // 5, fx + fw // 5: fx + 4 * fw // 5]
            before = float((chains.to_lin(x[sl]) @ chains.LUMA).mean())
            if before > 1e-4:
                self.gain = float((chains.to_lin(y[sl]) @ chains.LUMA).mean()) / before
        return y


def main():
    import enhance_lut
    assert enhance_lut.SHIPPED_RETOUCHER == SHIPPED, "beforeafter.SHIPPED is out of date"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=None, help="default: to the end of the take")
    ap.add_argument("--blur", action="store_true", help="also write a version with background blur on")
    ap.add_argument("--no-face", action="store_true", help="also write a version with no face-aimed processing (no face lift)")
    ap.add_argument("--no-svdlut", action="store_true", help="also write a version without the SVDLUT colour stage "
                    "(with --no-face: one version with both off)")
    ap.add_argument("--model", choices=tuple(NETS), default=SHIPPED, help="SVDLUT checkpoint for the extra "
                    f"version (PPR10K retoucher a/b/c, or fivek; the shipped net is {SHIPPED})")
    ap.add_argument("--strength", type=float, default=1.0, help="net strength S in [0, 2]: raw + S*(net - raw)")
    ap.add_argument("--neutral", action="store_true", help="divide out the tint the net's colour table gives greys")
    ap.add_argument("--face", type=int, choices=(-2, -1, 1, 2), help="also write a version at look step face N "
                    "(face lift target: -2 0.40, -1 0.425, default 0.45, 1 0.50, 2 0.55; combines with the flags below)")
    ap.add_argument("--anchor-unclipped", action="store_true", help="the highlight anchor's p95 leaves out clipped "
                    "pixels (L1 K1a; every version; suffix -auc)")
    ap.add_argument("--anchor-floor", type=float, default=None, help="the anchor's darken floor (default 0.4; every "
                    "version; suffix -afF)")
    ap.add_argument("--tone-mid", action="store_true", help="with --tonemap: keep midtones, move only bright and "
                    "dark areas (chains.LocalTone mid=True; suffix -tmidS)")
    ap.add_argument("--tonemap", type=float, default=0.0, help="also write a version with local tone mapping at "
                    "strength S in (0, 1] (chains.LocalTone, before the colour net; suffix -tmS)")
    ap.add_argument("--variant-only", action="store_true", help="skip the base chain (and --blur): raw against the "
                    "extra version only")
    ap.add_argument("--windows", help="START:COUNT[,START:COUNT...]: render only these runs of frames, each from fresh "
                    "chain state, joined in one video; the first %d frames of each are run but not scored" % WARMUP)
    a = ap.parse_args()
    if a.start < 0 or (a.frames is not None and a.frames < 1):
        sys.exit("--start must be >= 0 and --frames >= 1")
    net = (a.model, a.strength, a.neutral) != (SHIPPED, 1.0, False)
    if not 0 <= a.strength <= 2 or round(a.strength, 2) != a.strength:
        sys.exit("--strength must be in [0, 2] with at most 2 decimals (it names the output)")
    if not 0 <= a.tonemap <= 1 or round(a.tonemap, 2) != a.tonemap:
        sys.exit("--tonemap must be in [0, 1] with at most 2 decimals (it names the output)")
    if a.anchor_floor is not None and not (0 < a.anchor_floor <= 1 and round(a.anchor_floor, 2) == a.anchor_floor):
        sys.exit("--anchor-floor must be in (0, 1] with at most 2 decimals (it names the output)")
    if a.tone_mid and not a.tonemap:
        sys.exit("--tone-mid goes with --tonemap S")
    if a.tonemap and a.neutral:
        sys.exit("--tonemap does not combine with --neutral yet")
    if net and a.no_svdlut:
        sys.exit("--model, --strength and --neutral change the SVDLUT stage: they do not combine with --no-svdlut")
    if a.windows and (a.start or a.frames is not None):
        sys.exit("--windows replaces --start and --frames")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found: put it on PATH or set DESPUDDER_FFMPEG (see win/README.md)")

    take = Path(a.take)
    take = take if take.exists() else benchwin.RECORDINGS / take
    take = benchwin.private(take if take.suffix == ".nv12" else take.parent / (take.name + ".nv12"))
    meta = benchwin.take_meta(take)
    if (meta["width"], meta["height"]) != (chains.W, chains.H):
        sys.exit(f"the take is {meta['width']}x{meta['height']}; the chain expects {chains.W}x{chains.H}")
    if a.windows:
        try:
            wins = [tuple(int(v) for v in w.split(":")) for w in a.windows.split(",")]
        except ValueError:
            sys.exit("--windows: expected START:COUNT[,START:COUNT...]")
        if any(len(w) != 2 or w[0] < 0 or w[1] <= WARMUP or w[0] + w[1] > meta["frames"] for w in wins):
            sys.exit(f"--windows: each COUNT must exceed {WARMUP} and each window fit the take's {meta['frames']} frames")
        if any(s0 + c0 > s1 for (s0, c0), (s1, _) in zip(sorted(wins), sorted(wins)[1:])):
            sys.exit("--windows: windows must not overlap")
        warm = WARMUP
    else:
        stop = meta["frames"] if a.frames is None else min(meta["frames"], a.start + a.frames)
        wins, warm = [(a.start, stop - a.start)], 0
        if wins[0][1] < 1:
            sys.exit("no frames in that range")
    n = sum(c for _, c in wins)
    benchwin.use_models()
    if not cp.YUNET.exists():
        sys.exit(f"{cp.YUNET} missing (win\\fetch_models.py): without it no face is found and the face lift never runs")
    if any(w.startswith("(WARNING") for w in meta["assumed"]):
        sys.exit(f"the take's range is in doubt ({'; '.join(meta['assumed'])}): both halves would show wrong colours")
    if net and a.model != SHIPPED:  # export_svdlut.py fetches only the shipped b: the others on first use, pinned as bench
        from export_svdlut import CKPT_SHA, SVD
        from fetch_models import fetch

        f = "fiveK_sRGB" if a.model == "fivek" else f"ppr10K_{a.model}"
        sha = FIVEK_SHA if a.model == "fivek" else CKPT_SHA[a.model]
        if not fetch(benchwin.MODELS / "weights" / "svdlut" / f"{f}.pth", f"{SVD}/{f}.pth", sha):
            sys.exit(f"the {a.model} checkpoint is missing or does not match its pinned sha256")
    if a.blur and not a.variant_only:
        import background

        if not background.LONGPIPE.exists():
            sys.exit(f"--blur needs the segmentation net {background.LONGPIPE}: run fetch_models.py first, or leave "
                     "--blur off")
    # Variants: suffix -> (look, the chain sees faces, SVDLUT on, net). The flags below make one extra variant.
    face_step = f"-face{a.face:+d}" if a.face else ""
    look = {"face": a.face} if a.face else None
    plain = ("-noface" * a.no_face + "-nosvdlut" * a.no_svdlut + face_step + f"-net{a.model}" * (a.model != SHIPPED)
             + f"-s{a.strength:.2f}" * (a.strength != 1) + "-neutral" * a.neutral + f"-tm{'id' * a.tone_mid}{a.tonemap:.2f}" * (a.tonemap > 0)
             + "-auc" * a.anchor_unclipped + (f"-af{a.anchor_floor:.2f}" if a.anchor_floor is not None else ""))
    variants = {**({} if a.variant_only else {"": (None, True, True, None)}),
                **({"-blur": ({"background": "blur"}, True, True, None)} if a.blur and not a.variant_only else {}),
                **({plain: (look, not a.no_face, not a.no_svdlut,
                            (a.model, a.strength, a.neutral) if net else None)} if plain else {})}
    if not variants:
        sys.exit("--variant-only needs a version to render: add --no-face, --face, --model, --strength, ...")
    # Each run writes into its own folder, named by what it rendered; earlier runs' folders are never touched.
    tag = take.stem + "__" + (plain[1:] or "base") + "-blur" * (a.blur and not a.variant_only) + "-only" * a.variant_only + (
        "-w" + "-".join(f"{s}x{c}" for s, c in wins) if a.windows else
        f"-f{wins[0][0]}x{wins[0][1]}" if a.start or a.frames is not None else "")
    if tag.startswith("q1-orig"):  # the laptop keeps Q1's first outputs there
        sys.exit(f"refusing to write into {tag}: rename the take")
    out = benchwin.private(benchwin.DATA / "results" / "private" / tag)
    out.mkdir(parents=True, exist_ok=True)

    def build():
        """Fresh chain state per window: the stages, which ones see faces, where the net sits, the face probes."""
        runs, sees_face, net_at, probes = {}, {}, {}, {}
        for k, (look, face, svdlut, change) in variants.items():
            stages = chains.build_stages(chains.SHIPPED_CHAIN, look)
            at = [i for i, s in enumerate(stages) if isinstance(s, chains.Model)]
            assert len(at) == 1, "the shipped chain should hold exactly one SVDLUT stage"
            if not svdlut:
                del stages[at[0]]
            elif change:
                model, strength, neutral = change
                stages[at[0]] = chains.Model(NETS[model], strength=strength, neutral=neutral)
            if k == plain and a.tonemap:  # before the net (or where it was)
                stages.insert(at[0], chains.LocalTone(a.tonemap, mid=a.tone_mid))
                at[0] += 1
            for s in stages:
                if isinstance(s, chains.MafTone):
                    s.unclipped = a.anchor_unclipped
                    if a.anchor_floor is not None:
                        s.floor = a.anchor_floor
                if isinstance(s, chains.MafTone):
                    s.face = FaceProbe(s.face)
                    probes[k] = s.face
            runs[k], sees_face[k], net_at[k] = stages, face, (at[0] if svdlut else None)
        return runs, sees_face, net_at, probes

    # per version and window: lab_stats sums for the whole chain, then up to the net; face lift gain sum, count
    lab = {(k, w): np.zeros(2 * LAB_N + 2) for k in variants for w in range(len(wins))}
    clip = {(k, w): np.zeros(3) for k in variants for w in range(len(wins))}  # raw %, out % (max channel >= 254), frames
    mp4s = {k: out / f"beforeafter-{take.stem}{k}.mp4" for k in variants}
    encs = {k: encoder(p, 2 * chains.W, chains.H) for k, p in mp4s.items()}
    stills = {s + warm + (c - warm) * q // 4 for s, c in wins for q in ((1, 2, 3) if len(wins) == 1 else (2,))}
    with_face = done_frames = 0
    t_cpu, t0 = dict.fromkeys(variants, 0.0), time.perf_counter()
    done = False
    try:
        for w, (w_start, w_count) in enumerate(wins):
            runs, sees_face, net_at, probes = build()
            tracker = chains.FaceTracker()
            for j, (i, _, rgb) in enumerate(benchwin.take_frames(take, w_start, w_start + w_count)):
                # as chains.run_chain: the face tracker ticks every frame and sees YuNet every FACE_EVERY-th
                tracker.tick(chains.frame_ns(j))
                if j % chains.FACE_EVERY == 0:
                    tracker.observe(chains.faces_of(rgb))
                tracker.settle()
                with_face += tracker.face is not None
                scored = j >= warm and (j - warm) % 10 == 0
                for k, stages in runs.items():
                    if not sees_face[k]:  # the chain sees no face (--no-face)
                        ctx = {"face": None, "slots": [None] * chains.FACE_SLOTS, "primary": None}
                    else:
                        ctx = {"face": tracker.face, "slots": tracker.slots, "primary": tracker.primary}
                    x = rgb.astype(np.float32) / 255
                    c0 = time.process_time()
                    after_net = None
                    for si, s in enumerate(stages):
                        if k in probes:
                            probes[k].box = tracker.face
                        x = s(x, ctx)
                        if si == net_at[k]:
                            after_net = x
                    t_cpu[k] += time.process_time() - c0
                    if scored:
                        v = lab[k, w]
                        v[:LAB_N] += lab_stats(rgb, x, tracker.face)
                        if after_net is not None:
                            v[LAB_N:2 * LAB_N] += lab_stats(rgb, after_net, tracker.face)
                        if k in probes and sees_face[k] and probes[k].gain is not None:
                            v[-2:] += probes[k].gain, 1
                        clip[k, w] += ((rgb.max(axis=2) >= 254).mean() * 100, (x.max(axis=2) >= 253.5 / 255).mean() * 100, 1)
                    pair = np.concatenate([rgb, (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)], axis=1)
                    try:
                        encs[k].stdin.write(pair.tobytes())
                    except OSError:
                        sys.exit(f"ffmpeg stopped (exit {encs[k].wait()}) at frame {done_frames + 1}: see its message above")
                    if i in stills:
                        ok, png = cv2.imencode(".png", cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
                        if not ok:
                            sys.exit("PNG encode failed")
                        (out / f"beforeafter-{take.stem}{k}-{i}.png").write_bytes(png.tobytes())  # imwrite fails on non-ASCII paths
                done_frames += 1
                if done_frames in (10, n) or done_frames % 60 == 0:
                    cpu = ", ".join(f"{k or 'maf'} {t / done_frames:.2f}" for k, t in t_cpu.items())
                    print(f"frame {done_frames}/{n}: CPU s/frame {cpu}; wall {(time.perf_counter() - t0) / done_frames:.2f} "
                          "s/frame (offline CPU stand-in: not a speed result)", flush=True)
        done = True
    finally:
        for e in encs.values():
            try:
                e.stdin.close()
            except OSError:
                pass
            e.wait()
        bad = [k or "maf" for k, e in encs.items() if e.returncode]
        if not done or bad:  # never leave a truncated video under the real name
            for p in mp4s.values():
                p.unlink(missing_ok=True)
    if bad:
        sys.exit(f"ffmpeg failed for {bad}")
    for (k, w), v8 in lab.items():
        seg = f"window {wins[w][0]}:{wins[w][1]}" if a.windows else "frames"
        for where, v in (("whole chain", v8[:LAB_N]), ("up to the net", v8[LAB_N:2 * LAB_N])):
            if where == "up to the net" and variants[k][2] is False:
                continue
            face = (f"hue shift " + (f"{v[4] / v[5]:+.1f} deg ({v[5]:.0f} px)" if v[5] else "n/a (no coloured skin)")
                    + f", L change {v[6] / v[7]:+.1f}" if v[7] else "no face")
            print(f"lab {k or 'maf'}, {seg}, {where} vs raw: neutral b shift {v[0] / max(v[1], 1):+.2f} ({v[1]:.0f} px), "
                  f"coloured chroma x{v[2] / max(v[3], 1e-6):.2f} (block-mean x{v[8] / max(v[9], 1e-6):.2f}, "
                  f"C/L x{v[2] * v[11] / max(v[3] * v[10], 1e-6):.2f}), face {face}")
        c = clip[k, w]
        print(f"lab {k or 'maf'}, {seg}: clipped (max channel >= 254) raw {c[0] / max(c[2], 1):.2f} %, "
              f"out {c[1] / max(c[2], 1):.2f} %")
        g = v8[-2:]
        print(f"lab {k or 'maf'}, {seg}: face lift mean gain "
              + (f"x{g[0] / g[1]:.3f} (primary face, {g[1]:.0f} sampled frames)" if g[1] else "n/a (no face, or the chain sees none)"))
    print(f"done: {n} frames ({with_face} with a tracked face), {len(variants)} chain(s), {len(stills)} stills; assumed: "
          f"{', '.join(meta['assumed']) or 'nothing (MF reported range and matrix)'}; outputs in <data>\\results\\private\\{tag}")

if __name__ == "__main__":
    main()
