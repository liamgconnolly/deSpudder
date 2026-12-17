# Auto exposure: what we run, what we learned, and learned (NPU) options for later

Research note, 2026-12-17. It records why deSpudder's auto exposure is a classic algorithm today, and what it would take
to try a learned one on the NPU. Measurements are from Liam's Framework 13 Pro and its webcam.

## What runs today

`engine/crates/clearvideo/src/ae.rs` follows the logic of the Raspberry Pi camera's AGC in libcamera (BSD-2-Clause;
credited in NOTICE). Each frame costs a 256-bin luma histogram (every 4th row and column) and a few sums:

- It aims the frame's mean at 0.16 linear, with the face counted at half weight, and iterates 8 times for saturation.
- The top 2% of the frame (inter-quantile mean above the 98th percentile) is held between 0.5 and 0.8 of the
  session's brightest code. Up to `ae_clip` % may sit at white, for a lamp in shot.
- It moves in whole stops and jumps straight to the answer. It then holds until the scene stays out of band for
  5 s, so it never hunts between two levels. Nothing is smoothed (Liam asked for this after the first try pumped).

On this webcam it can only steer the camera's own AE: `ae = engine` (setting the exposure ourselves) is shelved.

## What the webcam allows (measured)

- **Hidden gain.** In auto mode the camera adds about 2.8 stops of analog gain. That gain drops to its minimum as soon
  as exposure is set by hand, with or without the Realtek DMFT. The same exposure value gave mean Y 110 in auto with
  backlight compensation (BLC) on, 61 in auto with BLC off, and 15.8 in manual. So setting the exposure from software
  gives a dark, unusable frame. The camera exposes no Gain, EV or ISO control.
- **Levers that keep the gain:** BLC 0..2 (moves the auto target by about 0.85 stop), ExposurePriority, and one
  exposure region of interest (RoiIspControl: control 0xC EXPOSUREMODE, max 1 ROI). With the DMFT on, its face AE fed
  that ROI.
- **The Realtek DMFT** (RsDMFTNB.dll) adds about 0.7 stop of digital lift in auto, plus sharpening, a pink skin tint
  and a temporal filter. That filter was most of the slow "swirl": blotch 3.97 with it on, 0.91 with it off. Liam
  keeps it off.
- **A vendor extension unit** (GUID 1229A78C-47B4-4094-B0CE-DB07386FB938) may carry a sensor gain command. Control 10
  reads as 8 bytes, and control 11 refuses GET. Its layout is unknown, and nothing is written there without Liam's OK
  and an undo.

## Learned auto exposure: the literature

| Work | What it learns | Fit for us |
|---|---|---|
| Onzon et al., *Neural Auto-Exposure for High-Dynamic Range Object Detection*, CVPR 2021 ([paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Onzon_Neural_Auto-Exposure_for_High-Dynamic_Range_Object_Detection_CVPR_2021_paper.pdf), [project PDF](https://light.princeton.edu/wp-content/uploads/2021/04/Neural_Auto_Exposure.pdf)) | Exposure from multi-scale histograms of raw HDR frames, trained end to end with an object detector | Its goal is detection, not natural-looking video, and it needs raw sensor data, which this webcam cannot send |
| Lee et al., *Learning to Control Camera Exposure via Reinforcement Learning*, CVPR 2024 ([paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Lee_Learning_to_Control_Camera_Exposure_via_Reinforcement_Learning_CVPR_2024_paper.pdf), [arXiv 2404.01636](https://arxiv.org/html/2404.01636v1)) | A small policy, trained in a simulator built from bracketed video, that adjusts the camera's exposure in real time | The closest fit, built for lightweight real-time control. But it acts on exposure directly, which we can't set without losing the hidden gain |
| *Efficient Camera Exposure Control for Visual Odometry via Deep RL*, 2024 ([arXiv 2408.17005](https://arxiv.org/html/2408.17005v2)) | A lightweight RL exposure agent | Tuned for visual odometry features, not appearance |
| Yang et al., *Personalized Exposure Control Using Adaptive Metering and RL*, 2018 ([arXiv 1803.02269](https://ar5iv.labs.arxiv.org/html/1803.02269)) | Metering weights and the exposure target, adapted to a user's preferences | Interesting for "match Liam's taste", but it needs preference data |

None of these ships weights we could drop in. A learned AE here means training our own small model.

## What would make a learned AE worth trying

1. **An action we can take.** Today that is only BLC, ExposurePriority and the exposure ROI, which is a coarse action
   space. A real exposure-plus-gain action needs the extension unit's gain command, if one exists.
2. **A training simulator from our own camera.** Record exposure brackets per scene (the Lee et al. approach), on the
   laptop only, under the no-images-leave-the-laptop rule.
3. **A tiny model.** The inputs we already compute (the 256-bin histogram, face mean, clipped share) feed a small MLP.
   That is a few thousand multiply-adds, cheaper on the GPU in the existing stats pass than a separate NPU dispatch.
   The NPU is only worth it if the model looks at the image itself, such as a downscaled frame for scene semantics.
4. **A bar to beat.** Compare against the libcamera-logic AE on the same takes: time to settle, number of changes per
   minute (none in steady light), highlight clipping, and face exposure. Liam judges by eye.

Until point 1 is solved, the classic AE plus the camera's own gain is the lighter and safer design. Bypassing the
Realtek DMFT did not solve it: with the DMFT off, manual exposure still drops the hidden gain (at -4: mean 82 in auto,
20 in manual), so that gain is the camera firmware's own. Lee et al. becomes the first thing to try once a gain
control we can set is found.
