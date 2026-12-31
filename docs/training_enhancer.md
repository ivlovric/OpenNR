# OpenNR Enhancer Training and Fine-Tuning

This guide explains how to train **OpenNR Enhancer** from scratch, how to fine-tune the released **OpenNR Enhancer** checkpoint, and how to export the result as a `.linalg` package that the plugin loads from `models/` without recompiling `OpenNR.dll`.

The script is [`tools/train_enhancer.py`](../tools/train_enhancer.py). It needs Python 3, PyTorch and NumPy.

## 1. Data Capture
Use the OpenNR **Capture** tab in-game to record paired bursts (raster input vs ray-traced or path-traced target):
- Required channels: **Color (HDR)**, **Depth**, **Motion vectors**.
- Optional: the 1/8-resolution 9-channel voxel GI probe, if you have it for those frames.
- Optional: **Reactive** and **Transparency**, useful for masking animated or translucent regions.
- Capture consecutive frames so temporal consistency can be trained. The model is meant to run every frame, with the previous enhancer output warped by the motion vectors as history.

## 2. Dataset Format
`--data` points at a folder of sequences. Each sequence is either a subfolder of per-frame files, or one `.npz`.

Per-frame files in a sequence folder, numbered from `0000`:

| File | Shape | Content |
|---|---|---|
| `0000_rgb.npy` | `H x W x 3` | raster input, display domain, sRGB `0..1` |
| `0000_target.npy` | `H x W x 3` | target frame, same domain |
| `0000_depth.npy` | `H x W` | log-linearized depth (`gdepth`) |
| `0000_mv.npy` | `H x W x 2` | motion vectors in pixels, current frame to previous frame |
| `0000_vox.npy` | `H/8 x W/8 x 9` | optional voxel GI probe |

`rgb`, `target` and `depth` may also be PNG images. A sequence `.npz` uses arrays `rgb` (or `x`), `target` (or `tgt`), `depth` (or `gdepth`), and optionally `mv` and `vox`, each with a leading frame axis.

If a sequence has no voxel probe, the probe input is zero. If it has no motion vectors, frames are trained without history.

## 3. Architecture
- Temporal U-Net, channels 16/32/48/64/96, about 627k parameters. The stem also sees the motion-warped previous output. The output is a per-channel gain and bias, blended with that history by a learned blend scale.
- Voxel GI probe injected at 1/8 resolution.
- Coloured-bounce gate, 3,937 parameters, added on top of the U-Net output.
- Checkpoints use the released v1 layout: a dict with `net`, `cfg` and `step`. Keys are `base.*` for the U-Net and `vox_rgb_gate.*` for the gate.

## 4. Training From Scratch
```powershell
python tools/train_enhancer.py --data dataset --out runs/enhancer --device auto --steps 4000 --crop 256 --seq-len 4
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `auto`, `cuda`, `xpu` or `cpu`. `auto` picks CUDA, then Intel XPU, then CPU. |
| `--steps` | `4000` | Optimizer steps. |
| `--lr` | `1e-4` | AdamW learning rate, weight decay 0, warmup then cosine decay to 0.15x. |
| `--crop` | `256` | Random spatial crop. |
| `--seq-len` | `4` | Consecutive frames per step. History is the previous output of the same crop, warped by the motion vectors. |
| `--edge` | `0.5` | Sobel edge L1 weight, added to pixel L1. |
| `--temporal` | `0.3` | Motion-warped temporal consistency weight on the residual. |
| `--finetune` | | Checkpoint to continue from. |
| `--export` | | After training, export the best checkpoint to this folder. |
| `--template` | | Released OpenNR Enhancer package folder, used by export. |
| `--name` | `opennr_enhancer` | Package and descriptor name. |

Validation runs during training and prints a table with validation PSNR and the two flicker measures separately:
- **T-flicker**: low-frequency luminance/colour pulsing between consecutive outputs, after motion warping, relative to the game input.
- **D-mutation**: high-frequency detail that changes between consecutive outputs, after motion warping, relative to the game input.

`ckpt_last.pt` and `ckpt_best.pt` are written to `--out`.

## 5. Fine-Tuning From the Released OpenNR Enhancer
The released OpenNR Enhancer PyTorch checkpoint is [`models/enhancer/opennr_enhancer_v1.pt`](../models/enhancer/opennr_enhancer_v1.pt) (about 2.4 MB). It loads strictly, with no missing and no unexpected keys.

```powershell
python tools/train_enhancer.py --data dataset --out runs/enhancer_ft --finetune models/enhancer/opennr_enhancer_v1.pt --lr 5e-5 --steps 2000
```

Use a lower learning rate than training from scratch so the released behaviour is preserved.

Train in the same display domain as the plugin default, `Tonemap = 2` (None, sRGB OETF).

## 6. Export to `.linalg`
The runtime package is the released v1 layout: `weights.bin` (U-Net weights in the GPU buffer layout), `vox_rgb_gate.bin` (`VRG1` header plus 3,937 FP32 values), `plan_linalg.txt`, `plan_plain.txt`, `io_layout.txt`, `cso/` and `cso_cs62/`.

The plans and compiled shaders depend on the architecture, not on the trained values, except the head shader, which contains the learned blend scale. Pass the released v1 package folder as `--template`. Export copies those files and replaces the two weight files.

```powershell
python tools/train_enhancer.py --export-only --ckpt runs/enhancer_ft/ckpt_best.pt --out export/my_enhancer --name my_enhancer --template models/linalg/enhancer_v1
```

Training can export at the end:

```powershell
python tools/train_enhancer.py --data dataset --out runs/enhancer_ft --finetune models/enhancer/opennr_enhancer_v1.pt --export export/my_enhancer --name my_enhancer --template models/linalg/enhancer_v1
```

The output folder contains:
- `linalg/<name>/` — the package
- `public/<name>.linalg` — the descriptor, with `plan=..\linalg\<name>` and `vox_rgb_gate=vox_rgb_gate.bin`

Copy `public/<name>.linalg` to `models/public/` and `linalg/<name>/` to `models/linalg/<name>/`. No rebuild of `OpenNR.dll` is needed.

If the blend scale changed during training, export recompiles the head shader. That needs a DirectX Shader Compiler that supports Shader Model 6.10 (`dxc` 1.10 or newer). Pass it with `--dxc` if it is not on `PATH`. If the blend scale is unchanged, the template shaders are copied as they are and `dxc` is not needed.

Without `--template`, export writes only `weights.bin`, `vox_rgb_gate.bin` and the descriptor. Copy the plans and shaders from the released v1 package before loading the model.

## 7. Hardware
- **NVIDIA CUDA**: `--device cuda`.
- **Intel XPU** (Arc): `--device xpu`, with an XPU build of PyTorch.
- **CPU**: `--device cpu`. Fine for export and for short checks. Full training is much slower.
- Export itself runs on CPU.

## 8. Regression Test
```powershell
powershell -File tests/run_enhancer_tool.ps1
```
The test runs on CPU. It exports a synthetic checkpoint, trains two synthetic steps, resumes with `--finetune`, and exports again.
