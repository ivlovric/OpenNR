# Third-Party Notices

OpenNR is licensed under the MIT License (see `LICENSE`). This project uses the following third-party libraries, SDK headers, and research foundations.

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

## Standalone Depth Detection & ReShade Attribution Note

`src/standalone/depth_tracker.cpp` is an independent, clean-room implementation written from scratch for OpenNR using Microsoft Detours. **No ReShade source code is included or copied.** The general post-processing technique of selecting a game's primary depth buffer by viewport/aspect matching, draw-call counting, and pre-clear snapshotting—as well as the standard depth linearization formula noted in `src/opennr.hlsl` and `src/capture.hlsl`—was popularized by **ReShade** and its `GenericDepth` add-on (Copyright (c) Patrick Mours, BSD-3-Clause).

## Model & Research Foundations

- **FLUX.2 Klein** (Black Forest Labs) — Base rectified-flow DiT architecture distilled and pruned for the OpenNR Diffuser models. Refer to Black Forest Labs' model license for weight distribution terms.
- **TAEF2** (madebyollin, MIT) — Tiny AutoEncoder for FLUX.2 used for fast latent decoding in OpenNR Diffuser packages.
- **KPCN** (Bako et al., *"Kernel-Predicting Convolutional Networks for Denoising Monte Carlo Renderings"*, SIGGRAPH 2017) — Architectural inspiration for OpenNR Denoiser (Neural KPCN).
- **A-SVGF / ReLAX** (Schied et al. / NVIDIA Real-Time Denoisers) — Reference algorithms for the non-neural fallback denoiser modes.
