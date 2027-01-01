# OpenNR_Bench

OpenNR_Bench is a standalone 64-bit DirectX 12 benchmark for the building blocks of the OpenNR networks (Diffuser and Enhancer). It needs no game and uses only synthetic random weights and inputs, so it ships no model weights.

Run it with no arguments on any DirectX 12 GPU from Intel, NVIDIA, AMD or another vendor. It selects the same shaders the OpenNR plugin selects for that GPU, measures each element, checks the results against a CPU reference, and writes a report you can send back.

## Get it

- **Prebuilt package:** download `OpenNR_Bench_v3.4.1.zip` from the [OpenNR releases](https://github.com/ivlovric/OpenNR/releases) and unzip it.
- **From this repository:** build it with `bench\build_bench_package.bat [output-directory]`. The script builds `OpenNR_Bench.exe`, compiles the shader bundle from `src\diffuser_shaders`, and copies the OpenNR Enhancer kernels from `models\linalg\enhancer_v1`. It needs Visual Studio 2022 with the C++ tools and a DirectX Shader Compiler (`dxc.exe`, version 1.10 or newer) on `PATH` or in the Windows SDK.

Requirements: Windows 10 or 11, a DirectX 12 GPU and its driver. The package includes the Agility SDK runtime in `D3D12\D3D12Core.dll`.

## Run

    OpenNR_Bench.exe

The run needs no arguments. It writes `report.txt` and `report.json` next to the executable.

Options:

- `--passes <N>` timed passes per element (default 10)
- `--warmup <N>` warmup passes per element (default 2)
- `--vendor <intel|amd|nvidia>` use another vendor's shader variant on this GPU
- `--portable` use the portable shaders, including focal attention
- `--force-cs62` use the cs_6_2 fallback shaders
- `--cso-dir <dir>` shader bundle (default `.\cso_bundle`)
- `--kernels-dir <dir>` OpenNR Enhancer kernel shaders (default `.\kernels\enhancer`)
- `--out-dir <dir>` where the reports are written (default: the executable's folder)
- `--repo <owner/repo>` GitHub repository for the issue (default `ivlovric/OpenNR`)
- `--no-submit` skip the GitHub prompt
- `--help` show the options

## What is measured

| Part | Elements |
| --- | --- |
| Diffuser transformer | W8A8 GEMMs at the real model shapes: qkv_img, out_img, ff_in, ff_out, qkv_txt, qkv_mlp, to_out |
| Diffuser transformer | W8A8 GEMMs at the MLP hidden width 4608 shapes: ff_in, ff_out, qkv_mlp, to_out |
| Diffuser transformer | W4A8 GEMMs: qkv_img, ff_in, to_out |
| Diffuser transformer | FP16 flash attention at 540p (S=4592), 24 heads, head dim 128 |
| Diffuser transformer | INT8 focal attention at 540p (S=4592), 720p (S=7712) and 1080p (S=16832), with the gain over the previous full attention |
| Diffuser elementwise | qknorm_rope, quant_a, SwiGLU (MLP hidden width 9216 and 4608) |
| Diffuser VAE encoder | FP16 3x3 convolutions, stride 1 and stride 2, at the encoder stages, plus a fused GroupNorm32+SiLU convolution |
| Diffuser VAE encoder | VAE mid attention, N=8160, D=512 |
| TAEF2 decoder | decoder 3x3 convolutions at 68x120, 136x240, 272x480 and 544x960 |
| OpenNR Enhancer | 1080p blocks E0.0, E1.0, E2.0, E3.0, B.0.p1 and D0.a |

The run also includes an A/B comparison of shader candidates for each kernel category and a synthetic Diffuser timeline at 540p and 720p, for a model with 1 single block and a model with 5 single blocks. The timeline reports focal attention together with the speedup and the milliseconds saved versus the previous full attention.

Each element runs warmup passes and then the timed passes; the report uses the median and also shows the minimum. GEMM and INT8 attention report TOPS, FP16 math reports TFLOPS, and elementwise kernels report GB/s. A small part of each output is compared with a CPU reference; the report gives the maximum absolute difference, PSNR, and pass or fail.

If the GPU has no Shader Model 6.10 Linear Algebra support, the cs_6_2 fallback shader is used where one exists and the element is marked `fallback`.

## Report

- `report.txt`: tables for every element, the A/B comparison, the synthetic timelines, and a final summary with the version, GPU, driver, OS, the selected shaders and the correctness totals.
- `report.json`: the same element results, grouped by network part. The format is described in `report.schema.json`.

## Submit

After the reports are written, OpenNR_Bench asks:

    Submit report as GitHub issue? [Y/n]

Answer yes to open a new GitHub issue in your browser. The title is `Bench: <GPU name> / driver <ver> / LinAlg tier <n>`, the label is `bench-report`, and the compact JSON is already filled in, so you only click **Submit new issue**. You can also open the [benchmark report form](https://github.com/ivlovric/OpenNR/issues/new?template=bench_report.yml) yourself and paste `report.json`. The tool uses no token and no login.

## Privacy

The report contains only the GPU name and adapter IDs, the driver version, the Windows build, DirectX 12 feature support, the selected shaders, and timings and correctness results. It contains no user name, computer name, file path or other personal data.
