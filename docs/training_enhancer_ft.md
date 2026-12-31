# OpenNR Enhancer Fine-Tuning Recipe

This guide outlines the standard recipe for fine-tuning **OpenNR Enhancer v1** on custom game captures recorded with the built-in **Capture** tab.

## 1. Data Capture
Use the OpenNR Capture tab in-game to record paired bursts (`rt_off` raster input vs `rt_on` / `pt_on` ray-traced or path-traced target):
- Required channels: **Color (HDR)**, **Depth**, **Motion vectors**.
- Recommended extra channels: **Reactive**, **Transparency** (for masking animated/translucent regions during temporal loss).
- Capture consecutive frame sequences (bursts) at native render resolution so temporal consistency can be trained properly.

## 2. Inputs & Architecture
- **Input tensor:** Current frame sRGB (display domain, auto-exposed), log-linearized depth (`gdepth`), motion-warped previous enhancer output (`hist_rgb`), validity mask (`has_history`), and 1/8-resolution 9-channel GPU voxel GI probe.
- **Output:** Residual RGB delta (`Y - X`) plus direct voxel colored bounce gate (with highlight rolloff `1 - y_base`).

## 3. Fine-Tuning Setup

Start from the released checkpoint `models/enhancer/opennr_enhancer_v1.pt`:

```powershell
python tools/train_enhancer.py --data dataset --out runs/enhancer_ft --finetune models/enhancer/opennr_enhancer_v1.pt --lr 5e-5 --steps 2000
```

- **Resolution / Crops:** Random consecutive-frame crops (e.g. `384x384` or `512x512`), sequences of 2–4 frames with motion-vector history rollout.
- **Optimizer:** AdamW (`lr = 1e-4` to `2e-4`, cosine decay, `weight_decay = 0`).
- **Loss:** Pixel L1 (`1.0`) + LPIPS perceptual (`0.2`) + Sobel/edge L1 (`0.5`) + motion-warped temporal consistency loss (separately tracking **T-flicker** low-frequency luminance/color pulsing and **D-mutation** high-frequency detail drift on valid warped pixels).
- **Tonemap domain:** Train in the same `Tonemap = 2` (None / sRGB OETF) display domain used by the plugin default.

## 4. Export to `.linalg`
Export the fine-tuned FP16 weights to an OpenNR `.linalg` package (weights + plan + `vox_rgb_gate` weights), place the package in `models/linalg/<name>/`, and add the `.linalg` descriptor in `models/public/`.
