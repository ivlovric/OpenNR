<p align="center"><img src="assets/opennr_logo.png" alt="OpenNR" width="160"></p>

# OpenNR

[![Website](https://img.shields.io/badge/Website-opennr.dev-0A7EA4)](https://opennr.dev) [![Version](https://img.shields.io/badge/Version-v1-blue)](https://github.com/ivlovric/OpenNR/releases) [![Build](https://img.shields.io/badge/Build-2026--12--31-informational)](https://github.com/ivlovric/OpenNR/releases) [![Code license: MIT](https://img.shields.io/badge/Code%20license-MIT-green)](LICENSE) [![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Ivlovric/OpenNR) [![Platform](https://img.shields.io/badge/Platform-DirectX%2012%20%2F%20Windows-lightgrey)](#gpu--driver-requirements)

**OpenNR** is an open, pure DirectX 12 HLSL real-time neural rendering plugin for PC games. It runs neural enhancers, 1-step neural diffusers, and ray-reconstruction denoisers directly inside a game's DX12 command stream using Shader Model 6.10 LinAlg Matrix (`dx::linalg`), with an automatic `cs_6_2` HLSL fallback for OpenNR Enhancer and OpenNR Denoiser, while OpenNR Diffuser models require SM 6.10 LinAlg—with zero vendor runtime dependencies (no TensorRT, OpenVINO, or ROCm DLLs required).

**Website:** [opennr.dev](https://opennr.dev): models, comparisons, install guide and research.

**Models:** OpenNR Enhancer and OpenNR Denoiser are included in the [GitHub release](https://github.com/ivlovric/OpenNR/releases) ZIPs. OpenNR Diffuser models and styles are downloaded separately from [Hugging Face](https://huggingface.co/Ivlovric/OpenNR).

## Before and after

| Game input | OpenNR Enhancer |
|---|---|
| <img src="assets/readme/enhancer_cp_before.jpg" alt="Cyberpunk 2077 game input" width="480"> | <img src="assets/readme/enhancer_cp_after.jpg" alt="Cyberpunk 2077 with OpenNR Enhancer" width="480"> |

Cyberpunk 2077: the game frame, and the same frame with OpenNR Enhancer.

| Game input | OpenNR Diffuser |
|---|---|
| <img src="assets/readme/diffuser_re9_before.jpg" alt="Resident Evil Requiem Demo game input" width="480"> | <img src="assets/readme/diffuser_re9_after.jpg" alt="Resident Evil Requiem Demo with OpenNR Diffuser" width="480"> |

Resident Evil Requiem Demo: the game frame, and the same frame with OpenNR Diffuser.

## Custom styles

A `.kstyle` file gives the Diffuser your own custom style. Anyone can create a custom `.kstyle` from their own text prompt, drop it into the model's `styles` folder, and pick it in the **Diffuser style** menu.
The six included styles (Game faithful, Realistic, Cinematic noir, Golden hour, Anime cel, Neon Cyberpunk) are just examples.
See [Creating Custom Diffuser Styles](docs/creating_styles.md) and `tools/make_kstyle.py` (`python tools/make_kstyle.py --help`).


## Models & Features

- **OpenNR Enhancer** — Real-time temporal neural lighting & GI enhancer with an 1/8-res GPU voxel GI probe, colored bounce gate, and reactive/transparency-aware temporal stability.
- **OpenNR Diffuser** — 1-step pruned & temporally distilled FLUX.2 Klein neural diffuser with hot-swappable `.kstyle` prompt embeddings (`Game faithful` baseline via `game_faithful.kstyle`, plus custom styles and a Style Strength slider).
- **OpenNR Denoiser** (plus `A-SVGF` and `ReLAX` fallbacks) — Real-time ray-reconstruction denoiser for DLSS-RR games via the OpenNR `dlssd` stub.
- **Built-in Capture Tab** — In-game OpenEXR burst and RT-pair capture (HDR color, depth, motion vectors, reactive/transparency masks, and DLSS-RR G-buffer channels) for independent dataset creation and fine-tuning.

## Operating Modes

### Mode 1: OptiScaler (Recommended for games with an upscaler)
Supports **DX12**, **Vulkan**, and **DX11** (via OptiScaler's `Dx11withDx12` bridge) with full SM 6.10 LinAlg acceleration.
1. Install OptiScaler in your game directory.
2. Place `OpenNR.dll` and your `models/` folder in OptiScaler's plugin/custom upscaler directory and select **OpenNR** as the upscaler (for DX11 games, set `Dx11Upscaler = OpenNR` in `OptiScaler.ini`).
3. Open OptiScaler's menu using **OptiScaler's own configured hotkey** and open the **OpenNR** tab.

### Mode 2: Standalone (DX11 & DX12 games without an upscaler)
Supports **DX11** and **DX12** games that do not ship DLSS/FSR/XeSS.
1. Copy the Standalone `OpenNR.dll` as `dxgi.dll` (the default proxy name) next to the game executable. If the game ignores a local `dxgi.dll`, or another mod (e.g. ReShade or another injector) already uses `dxgi.dll`, rename it to `version.dll` or `winmm.dll`. Use only one copy. Only these three names are supported.
2. Place models and Agility SDK binaries under `<game>\OpenNR\models\public\` and `<game>\OpenNR\D3D12\`.
3. Press **`End`** (the built-in Standalone default hotkey) in-game to open the OpenNR overlay.

## Settings

- **Standalone:** `<game>\OpenNR\OpenNR.ini`. The Standalone package includes this file with all default settings and a short comment for each key. The same commented file is available as [OpenNR.ini](OpenNR.ini).
- **OptiScaler:** the `[Plugin.OpenNR]` section of `OptiScaler.ini`. It uses the same keys and defaults as `[Plugin.OpenNR]` in [OpenNR.ini](OpenNR.ini). The OpenNR Denoiser has its own settings in `OptiScaler\custom\OpenNR\dlssd\OpenNR_dlssd.ini`.

You can also change settings in the OpenNR overlay. Close the game before editing the settings file.

## GPU & Driver Requirements

OpenNR runs on DirectX 12 GPUs. With a driver that exposes **Shader Model 6.10 LinAlg Matrix (`dx::linalg`)** (Agility SDK 1.621+), the networks run on the GPU's matrix units. Without it, OpenNR Enhancer and OpenNR Denoiser use a slower standard HLSL compute fallback, and OpenNR Diffuser models are unavailable.

| GPU | SM 6.10 LinAlg | Driver |
|---|---|---|
| Intel Arc B-Series, Intel Core Ultra 200V / Series 3 | Yes | [Intel Graphics Beta Preview Driver](https://www.intel.com/content/www/us/en/download/934191/Intel-Graphics-Beta-Feature-Driver.html) 32.0.101.9263 or newer. The regular WHQL driver 32.0.101.9261 does not include LinAlg. |
| Intel Arc A-Series | No | Fallback only. |
| AMD Radeon RX 9000, Radeon AI PRO R9700 / R9600 | Yes | [AMD Software: Agility SDK Retail Edition 26.20.12.04](https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-MS-AGILITY-SDK-26-20-12-04.html) |
| AMD Radeon RX 7000 and older | No | Fallback only. |
| NVIDIA GeForce RTX (all) | Yes | [NVIDIA developer driver 635.05](https://developer.nvidia.com/downloads/assets/secure/geforce-drivers/635.05_gameready_win11_win10-dch_64bit_international.exe) (free NVIDIA Developer Program account required). |
| Qualcomm Adreno (Windows on Snapdragon) | Planned | A future [Qualcomm driver](https://softwarecenter.qualcomm.com/catalog/item/Windows_Graphics_Driver). Fallback until then. |

Full driver guide: [opennr.dev/install](https://opennr.dev/install#drivers).

## Model Downloads

| Module | Where to get it |
|---|---|
| OpenNR Enhancer | Included in both release ZIPs on [GitHub Releases](https://github.com/ivlovric/OpenNR/releases). Ready to use, no extra download. |
| OpenNR Denoiser | Included in both release ZIPs on [GitHub Releases](https://github.com/ivlovric/OpenNR/releases). Ready to use, no extra download. |
| OpenNR Diffuser models and styles | [Hugging Face](https://huggingface.co/Ivlovric/OpenNR). Download separately. |

To install a Diffuser model from Hugging Face, place its `.linalg` descriptor in `models/public/` and its package folder in `models/linalg/<package>/`. Styles (`.kstyle`) go into the model's `styles` folder.

The OpenNR Enhancer training checkpoint for fine-tuning is also on [Hugging Face](https://huggingface.co/Ivlovric/OpenNR).

### Download everything at once

**Windows PowerShell, no installation needed** (no Python required):

```powershell
$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol='Tls12'
$r='Ivlovric/OpenNR'; $d="$PWD\OpenNR_models"
foreach($f in (Invoke-RestMethod "https://huggingface.co/api/models/$r").siblings.rfilename){ $o=Join-Path $d $f; New-Item -ItemType Directory -Force (Split-Path $o) | Out-Null; Invoke-WebRequest "https://huggingface.co/$r/resolve/main/$f" -OutFile $o; $f }
```

**Alternative: Hugging Face CLI** (requires [Python](https://www.python.org/downloads/windows/) and a current `huggingface_hub`, which provides the `hf` command in place of the older `huggingface-cli`):

```powershell
pip install -U huggingface_hub
hf download Ivlovric/OpenNR --local-dir OpenNR_models
```

To download only some files, use `--include`, for example only the styles:

```powershell
hf download Ivlovric/OpenNR --local-dir OpenNR_models --include "*.kstyle"
```

Without an existing Python installation, you can install the CLI with Hugging Face's [standalone installer](https://huggingface.co/docs/huggingface_hub/guides/cli): `irm https://hf.co/cli/install.ps1 | iex`.

**Alternative: Git with Git LFS:**

```powershell
git lfs install
git clone https://huggingface.co/Ivlovric/OpenNR OpenNR_models
```

After downloading, copy the `public` and `linalg` folders from each model folder inside `OpenNR_models\diffusers\` into your OpenNR models folder (`<game folder>\OptiScaler\custom\OpenNR\ffx\models` for OptiScaler or `<game folder>\OpenNR\models` for Standalone), merging them with the existing folders; the styles are included in each model's `linalg\<package>\styles` folder.

## Building from Source

Requirements: Windows 10/11 x64, Visual Studio 2022 or newer (C++20, MASM), CMake 3.20+, and the Windows 11 SDK (for `dxc.exe`).

All third-party headers and libraries are vendored in `deps/` (DirectX 12 Agility SDK 1.621 headers, Dear ImGui, Microsoft Detours, AMD FidelityFX SDK v2 headers, OptiScaler plugin SDK header, Streamline headers, ONNX Runtime and DirectML headers, and the DXC HLSL headers with `dx/linalg.h`), so a fresh clone builds without any external SDK paths.

One configure and one build produce both `OpenNR.dll` (in `build/Release/`) and `OpenNR_dlssd.dll` (the DLSS Ray Reconstruction provider, also in `build/Release/`):

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

`OpenNR_dlssd.dll` can be skipped with `-DOPENNR_BUILD_DLSSD=OFF`. The NVIDIA NGX headers (`nvsdk_ngx_defs.h`, `nvsdk_ngx_params.h`) are not included in this repository; when `OpenNR_dlssd.dll` is built, CMake downloads these two official NVIDIA DLSS SDK headers at configure time from the pinned NVIDIA/DLSS commit `9981c63` (v310.9.16) into the build directory and checks their SHA256. To use a local copy instead, pass `-DNGX_INC=<path-to-NVIDIA-DLSS-include>`. The vendored dependency locations can be overridden with `-DAGILITY_INC=`, `-DFFX_INC=`, `-DOPTI_SDK=`, `-DIMGUI_DIR=`, `-DDETOURS_INC=`, `-DDETOURS_LIB=`, `-DSL_INC=`, `-DNGX_INC=`, `-DORT_INC=` and `-DDML_INC=`.

The denoiser shaders embedded in `OpenNR_dlssd.dll` are precompiled into `dlssd/src/zt/gen/*.h` and committed, so no shader regeneration is needed to build.

You can also run `scripts\build\build.bat [build-directory]` to build both DLLs. To compile the Diffuser shaders, run `scripts\build\build_diffuser_shaders.bat [output-directory]`.

Run CPU-only pre-build regression tests in `tests/` before deploying a new `OpenNR.dll`. Test scratch files go to `tmp/` in the repository (override with the `OPENNR_TMP` environment variable).

## Training Recipes

- [Enhancer Training and Fine-Tuning](docs/training_enhancer.md) - train or fine-tune OpenNR Enhancer and export a .linalg package for models/.
- [Denoiser Training Recipe](docs/training_denoiser.md) - train or fine-tune OpenNR Denoiser and export external .onrd weights for models/denoiser/.
- [Creating Custom Diffuser Styles](docs/creating_styles.md) - generate your own .kstyle presets from a text prompt with tools/make_kstyle.py (CPU only, no retraining).
- [OpenNR_Bench](bench/README.md) - standalone DirectX 12 benchmark of the OpenNR network building blocks; run it with no arguments on any GPU and submit the report.

## License & Attributions

- **Plugin code:** [MIT License](LICENSE).
- **OpenNR Diffuser weights:** [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Modified derivative of FLUX.2 [klein] 4B by Black Forest Labs; see [NOTICE](NOTICE).
- **TAEF2 encoder and decoder:** MIT License, Copyright (c) 2023 Ollin Boer Bohan.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party library licenses and attributions.
