# OpenNR Denoiser Training Recipe

This guide outlines the recipe for training or fine-tuning **OpenNR Denoiser** for DLSS Ray Reconstruction games, and how to ship trained weights as an external `.onrd` file.

## 1. Data Capture
With the OpenNR `dlssd` stub active in a DLSS-RR game (such as Cyberpunk 2077 with Ray Reconstruction enabled), use the **Capture** tab with all **Ray reconstruction G-buffer** channels enabled:
- **Inputs:** Noisy radiance (Color HDR), **Diffuse albedo**, **Specular albedo**, **Normals**, **Roughness**, **Hit distance**, **Depth**, and **Motion vectors**.
- **Targets:** Converged high-SPP / path-traced reference frames (captured via static camera bursts averaged in linear HDR).

## 2. Architecture
- **Kernel-Predicting Convolutional Network** operating on demodulated diffuse/specular signals with G-buffer feature guidance (albedo, normals, roughness, depth, hit distance).
- The network is three per-pixel MLPs with **7,408 parameters** in total: `K1A` 32-32-32-32-16, `K2` 32-32-32-16 and `K3` 32-16-16-16.
- Temporal accumulation buffer reprojected with game motion vectors and disocclusion/reactive rejection before kernel filtering.
- Designed to fit cleanly in FP16 for Shader Model 6.10 LinAlg Matrix (`dx::linalg`) with an identical `cs_6_0`/`cs_6_2` HLSL fallback.

## 3. Training Setup
- **Domain:** Log-compressed linear HDR (`log1p`) for radiance stability across high dynamic range highlights.
- **Optimizer:** AdamW (`lr = 2e-4`, cosine schedule, warmup 100 steps).
- **Loss:** Relative L1 / SMAPE in linear HDR + perceptual/gradient L1 + motion-warped temporal loss (measuring T-flicker and high-frequency detail stability separately on valid pixels).

## 4. External weights: the `.onrd` file format
Trained weights do not need to be baked into a DLL. Save them as a `.onrd` file and copy it into the plugin's `models\denoiser\` folder.

A `.onrd` file is 14,848 bytes, little-endian:

| Offset | Size | Field | Value |
|---:|---:|---|---|
| 0 | 4 | magic | `ONRD` |
| 4 | 4 | `uint32` version | 1 |
| 8 | 4 | `uint32` header bytes | 32 |
| 12 | 4 | `uint32` parameter count | 7408 |
| 16 | 4 | `uint32` dtype | 1 (IEEE FP16) |
| 20 | 4 | `uint32` payload bytes | 14816 |
| 24 | 4 | `uint32` layout | 1 (row-major `[out][in]` weights, then bias, per layer) |
| 28 | 4 | `uint32` reserved | 0 |
| 32 | 14816 | 7,408 x FP16 weights | exact GPU buffer layout of the built-in weights |

Weight order inside the payload (parameter offsets):

| MLP | Layers | Offsets |
|---|---|---|
| `K1A` | 32x32, 32x32, 32x32, 16x32 (+ biases) | 0, 1056, 2112, 3168 |
| `K2` | 32x32, 32x32, 16x32 (+ biases) | 3696, 4752, 5808 |
| `K3` | 16x32, 16x16, 16x16 (+ biases) | 6336, 6864, 7136 |

Each layer stores its `[out][in]` weight matrix first, then its `[out]` bias.

## 5. Exporting trained weights
Use [`tools/export_opennr_denoiser.py`](../tools/export_opennr_denoiser.py) (Python 3, standard library only; `.npy`/`.npz` input needs NumPy):

```powershell
# raw 14,816-byte FP16 dump in the layout above
python tools/export_opennr_denoiser.py pack weights.bin models/denoiser/my_denoiser.onrd

# NumPy .npz with arrays k1a_w0..k1a_b3, k2_w0..k2_b2, k3_w0..k3_b2 (w as [out][in], like nn.Linear)
python tools/export_opennr_denoiser.py pack weights.npz models/denoiser/my_denoiser.onrd

# the built-in OpenNR Denoiser weights
python tools/export_opennr_denoiser.py pack --builtin models/denoiser/opennr_denoiser_v1.onrd

python tools/export_opennr_denoiser.py check models/denoiser/my_denoiser.onrd
python tools/export_opennr_denoiser.py unpack models/denoiser/my_denoiser.onrd weights.bin
```

The exporter rejects a wrong parameter count and NaN/Inf values.

## 6. How OpenNR loads `.onrd` files
- **OptiScaler mode:** `<plugin folder>\models\denoiser\*.onrd` (next to `models\public`).
- **Standalone mode:** `<game>\OpenNR\models\denoiser\*.onrd`.
- `OpenNR.dll` scans that folder at startup and writes the result to `OpenNR.log`. The `dlssd` stub, which runs the OpenNR Denoiser, takes the selected weights from `OpenNR.dll` when the denoiser starts, so a changed file is picked up after restarting the game.
- **Selection is automatic, no UI setting:** `opennr_denoiser_v1.onrd` if it is present and valid, otherwise the first valid `*.onrd` in alphabetical order.
- **Built-in fallback:** files with a bad magic, unsupported version, wrong size or parameter count, or non-finite weights are skipped and logged. If no valid `.onrd` file exists, the built-in OpenNR Denoiser weights are used, so a missing or broken file never disables the denoiser.
- The repository ships [`models/denoiser/opennr_denoiser_v1.onrd`](../models/denoiser/opennr_denoiser_v1.onrd) (14,848 bytes), identical to the built-in v1 weights, as a starting point for fine-tuning.

Before shipping, verify bit-parity between the SM 6.10 LinAlg path and the HLSL fallback.
