# Lessons (deSpudder)

Each line is a rule plus the failure that produced it. Add a line when a run is wasted, an assumption proves wrong, or
Liam corrects how work is done. The seeded lines below came from the project scaffold, which is not in this repo.

## Seeded from the scaffold (2026-12-15)
- Approve at round level (problem, hypothesis, knobs), not per step; then run back to back.
- Compare like with like: same clip, same lighting, same settings; quote changes against run-to-run scatter.
- Do not abandon a line of work on reasoning alone. Run it; if nothing helps, audit the measurement first.
- Container disk is temporary: push or copy out anything worth keeping.
- Environment facts (devices, paths, driver versions) go stale; re-check before relying on a remembered one.

## This project
- Liam's laptop runs Windows; upstream is Linux only. Plan for Windows first (2026-12-15).
- Test on the real laptop and webcam, not in simulation (Liam, 2026-12-15).
- A run recipe sent outside the README must name every option a tool defaults differently from the plan: `mftool intervals` defaulted to MJPG, exited 1 at once on this NV12-only webcam, and the first P1 power run was wasted (2026-12-15). Check exit codes after every device run.
- Windows lists an MF virtual camera as "<name> (Windows Virtual Camera)", not by the name given to MFCreateVirtualCamera; an exact-name lookup found nothing and Stage 0b stopped at its first step (2026-12-16). Match by prefix and print what was seen on a miss. IMFVirtualCamera::AddProperty was refused (Access denied) because it needs an administrator caller (Microsoft docs); the camera's attributes do reach the source.
- In Frame Server, vcamsrc never got SetD3DManager, so every sample went out through the CPU copy even to a GPU app (Stage 0b, 2026-12-16). The source now copies on the GPU whenever the allocator's buffer is a DXGI buffer, using that texture's own device, and it logs on every open whether a manager and a DXGI buffer were seen (not yet confirmed on the laptop).
- 2026-12-16: A failed `Gpu::new` segfaulted instead of returning an error, because dropping the only ash `Entry` unloads libvulkan before `destroy_instance` runs. Keep the `Entry` alive until the instance is gone.
- Runs of record are made with the settings app (deSpudder.exe) closed, and `vcamctl cycle` is never run with it open: both write `%APPDATA%\deSpudder\settings.txt`, so the run would not be on the settings it names (2026-12-17).
