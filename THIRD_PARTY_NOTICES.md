# Third-Party Notices

The OpenNR plugin code is licensed under the MIT License (see `LICENSE`). The OpenNR Diffuser weights are licensed under the Apache License 2.0 (see `NOTICE`). This project uses the following third-party libraries, SDK headers, and research foundations.

## Bundled / Linked Software & Headers

| Component | License | Usage in OpenNR |
| --- | --- | --- |
| **Dear ImGui** (Omar Cornut & contributors) | MIT | Standalone overlay UI (`imgui.cpp`, `imgui_draw.cpp`, `imgui_tables.cpp`, `imgui_widgets.cpp`, `imgui_impl_win32.cpp`, `imgui_impl_dx11.cpp`, `imgui_impl_dx12.cpp`). |
| **OptiScaler Plugin SDK** (`optiscaler_plugin.h`, Copyright (c) 2026 OptiScaler contributors) | MIT | Plain-C plugin API header only. OptiScaler itself is GPL-3.0 and is **not** linked into or embedded in `OpenNR.dll`. |
| **Microsoft Detours** (v4.0.1, Copyright (c) Microsoft Corporation) | MIT | Standalone DX11/DX12 depth-tracker and swapchain hooks (`detours.h`, `detours.lib`). |
| **AMD FidelityFX SDK v2** (headers) | MIT | Upscaler dispatch/context interface structures (`ffx_api.h`, `ffx_upscale.h`, `ffx_api_dx12.h`). |
| **Microsoft DirectX 12 Agility SDK & DirectX Shader Compiler (DXC)** | MIT / Microsoft DirectX SDK | Direct3D 12 headers, Shader Model 6.10 LinAlg Matrix (`dx::linalg`) intrinsics, and build-time HLSL compilation. |
| **Intel XeSS SDK** (headers, `src/xess/xess.h`, `src/xess/xess_d3d12.h`, Copyright (c) 2026 Intel Corporation) | MIT | Optional chained XeSS upscaler ABI definitions. |
| **NVIDIA Streamline SDK** (headers) | MIT | Struct layout definitions for optional camera pose capture (`src/sl_pose.h`); nothing linked. |
| **miniz** (`src/miniz.c`, `src/miniz.h`, `src/miniz_LICENSE.txt`) | MIT | ZIP compression for OpenEXR capture output (`src/exr_write.cpp`). |
| **ONNX Runtime & DirectML** (headers, optional legacy backend) | MIT | Optional legacy `.onnx` execution path; not required by the pure DX12 `.linalg` runtime. |

### ReShade

OpenNR's standalone depth buffer selection (`src/standalone/depth_tracker.cpp`) follows the approach used by ReShade and its Generic Depth add-on: viewport and aspect-ratio matching, draw-call counting, and copying the depth buffer before it is cleared. The depth linearization in `src/opennr.hlsl` and `src/capture.hlsl` uses the standard formula.

ReShade: https://github.com/crosire/reshade, Copyright (c) Patrick Mours, BSD-3-Clause.

## Model & Research Foundations

- **FLUX.2 [klein] 4B** (Black Forest Labs) — Apache License 2.0. The OpenNR Diffuser weights are a modified derivative of FLUX.2 [klein] 4B: distilled to one step, pruned to smaller tiers, given a temporal history input and focal attention, and quantized for the DirectX 12 runtime. They are distributed under the Apache License 2.0. See [NOTICE](NOTICE).
- **TAEF2** (madebyollin, MIT License, Copyright (c) 2023 Ollin Boer Bohan) — Tiny AutoEncoder for FLUX.2 used for encoding and decoding in OpenNR Diffuser packages, modified with gated encoder-decoder skips.
- **Kernel-Predicting Convolutional Networks** (Bako et al., *"Kernel-Predicting Convolutional Networks for Denoising Monte Carlo Renderings"*, SIGGRAPH 2017) — Architectural inspiration for OpenNR Denoiser.
- **A-SVGF / ReLAX** (Schied et al. / NVIDIA Real-Time Denoisers) — Reference algorithms for the non-neural fallback denoiser modes.
