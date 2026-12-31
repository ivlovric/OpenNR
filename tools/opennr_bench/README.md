# OpenNR_Bench

Standalone 64-bit DirectX 12 benchmark for the building blocks of the OpenNR networks.
It does not need a game, and it ships no model weights and no reference images.

OpenNR_Bench measures each core element separately, on synthetic random weights and inputs.
Every element is checked against a CPU reference computed on a small sub-tile.

## What is measured

| Network | Elements |
| --- | --- |
| Klein DiT | W8A8 GEMM at the real 5D+20S / 4D+8S shapes: qkv_img, out_img, ff_in, ff_out, qkv_txt, qkv_mlp, to_out |
| Klein DiT (w50) | W8A8 GEMM at the 4D+8S-w50 MLP shapes: ff_in, ff_out, qkv_mlp, to_out |
| Klein DiT | W4A8 GEMM: qkv_img, ff_in, to_out |
| Klein DiT | Flash attention FP16, S=4592, 24 heads, head dim 128 (960x540) |
| Klein DiT | Full and focal flash attention INT8 at 540p (S=4592), 720p (S=7712), 1080p (S=16832), 24 heads, head dim 128 |
| DiT elementwise | qknorm_rope, quant_a, SwiGLU (full width and w50) |
| Klein VAE encoder | FP16 3x3 conv, stride 1 and stride 2, at the encoder stages, plus fused GroupNorm32+SiLU conv |
| Klein VAE encoder | VAE mid attention, N=8160, D=512 |
| TAEF2 decoder | decoder 3x3 convs at 68x120, 136x240, 272x480 and 544x960 |
| OpenNR Enhancer | 1080p blocks E0.0, E1.0, E2.0, E3.0, B.0.p1 and D0.a, with synthetic weights |

The shader variant is the one the plugin selects for the GPU vendor (Intel, AMD or NVIDIA) and the GPU's supported LinAlg matrix shapes.
Use `--vendor intel|amd|nvidia` to select another vendor's variant on this GPU.

If the GPU has no SM 6.10 Linear Algebra support (LinAlg tier 0), or `--force-cs62` is given,
the cs_6_2 fallback shader is used where one exists and the element is marked `fallback`.
INT8 flash attention has no cs_6_2 version; it is reported as skipped in that case.

## Timing

Each element runs 2 warmup passes and 10 timed passes. The report uses the median.
GEMM and INT8 attention report TOPS, FP16 math reports TFLOPS, and elementwise kernels report GB/s.
The percentage of peak is filled in only where the peak is known (Intel Arc B580 and B570); otherwise it is blank.

## Correctness

A small sub-tile of the output is compared with the CPU reference.
The report gives the maximum absolute difference, PSNR, and pass or fail.

## Running

    OpenNR_Bench.exe
    OpenNR_Bench.exe --no-submit
    OpenNR_Bench.exe --vendor amd --out-dir D:\bench_out

Options:

- `--passes <N>` timed passes (default 10)
- `--warmup <N>` warmup passes (default 2)
- `--force-cs62` force fallback shaders
- `--vendor <intel|amd|nvidia>` shader variant override
- `--cso-dir <dir>` shader bundle (default `.\cso_bundle`)
- `--kernels-dir <dir>` OpenNR Enhancer kernel shaders (default `.\kernels\enhancer`)
- `--out-dir <dir>` where report.json and report.txt are written
- `--repo <owner/repo>` GitHub repository for the issue (default `ivlovric/opennr`)
- `--no-submit` skip the GitHub prompt

The package includes Agility SDK 1.621 in `D3D12\D3D12Core.dll`.

## Reports

- `report.json` full report, grouped by network, schema in `report.schema.json`
- `report.txt` the same results as a table, plus one summary line per element

After the reports are written, OpenNR_Bench asks:

    Submit report as GitHub issue? [Y/n]

On yes it opens the default browser at a new GitHub issue with the title
`Bench: <GPU name> / driver <ver> / LinAlg tier <n>` and the label `bench-report`.
The compact JSON is already in the issue body, so you only click Submit.
The URL stays under 6000 characters. If the report is larger, the least important element rows
are dropped first and the JSON contains `"truncated": true`. The full report stays in report.json.
No token or login is used by the tool.

The issue form is `.github/ISSUE_TEMPLATE/bench_report.yml`.

## Privacy

Only GPU and adapter IDs, driver version, Windows build, D3D12 feature support, the selected shader
variant, and timings and correctness results are reported. No username, host name, file path or personal data.

## Version 3.2.0: synthetic focal attention

The standard run compares full and focal INT8 attention at 540p, 720p and 1080p using identical synthetic inputs.
When the GPU supports I8 8x32x16, Intel uses the Intel shader and NVIDIA the NVIDIA shader; otherwise, and on AMD and other GPUs, the spec-portable shader is used.
Both element timings measure the attention kernel alone. The 540p timeline also reports a focal attention variant.

## Version 3.1.0: 540p timeline

The synthetic whole-model timeline replays the real 540p plan (resolution mode 2).
The buffer is 960x544 because 540 is reflect-padded by 2 rows. The latent is 34x60,
so there are 2040 image tokens, 2040 reference/history tokens and 512 text tokens.
S_TOT is 4592. Image plus reference is 4080. mlp_hidden is 4608.

Version 3.0.0 used S_ALL=1532 and S_IMG=1020, and labelled some 540p shapes as 1080p.
Those counts were the TAEF bottleneck grid divided again, not the DiT token count.
The timeline also missed quant_a on linears that are not fused with LayerNorm, and it
recorded TAEF2 GroupNorm pool passes with op 4 while launching the split op 6/7 grids.
That pool mismatch made the timeline much slower. Both are fixed.

A/B rows now use the real 540p shapes: SwiGLU M=4080 and M=4592, single-block qkv_mlp
chunk M=1792, to_out M=4592, attention S=4592. A candidate replaces the baseline only
if it is faster by more than 3% and by more than half the sum of the two IQRs.
The winner set is kept only if the whole timeline is more than 2% faster on both 3D+1S and 3D+5S.

Compare the timeline with the real engine using the same shader set.
On Arc B580 the default is the Intel set. The figures 116.62 ms and 203.8 ms are that Intel path.
--portable selects the portable shaders, which are slower.

B580 medians after the fix:

| Shader set | Timeline 3D+1S | Real engine 3D+1S | Timeline 3D+5S | Real engine 3D+5S |
| --- | ---: | ---: | ---: | ---: |
| Intel | 107.39 ms | 115.97 ms | 187.58 ms | 200.78 ms |
| Portable | 143.68 ms | 148.05 ms | 241.86 ms | 248.22 ms |

The timeline is still faster than the real engine: about 8.6 ms and 13.2 ms on Intel (about 7%),
and about 4.4 ms and 6.4 ms on portable (about 3%). No scale factor is applied.
The remaining gap is not fully isolated. The synthetic timeline uses a smaller reused buffer set
than the real weights and activations, so cache behaviour can differ. A few copies are modelled
but the real buffers and offsets are not identical.

UAV barriers + gaps is measured separately and is about 0.003 ms on the B580, so the old constant
0.00 was rounding, not a missing barrier cost hidden from the total. The frame total is the time
from the first timestamp to the last.

Some elem_ops dispatches exceed 65535 groups in X (4 in 3D+1S, 8 in 3D+5S). The engine records
the same 1D dispatches, so this is not a bench-only cap.
## Version 3.3.0: report for any GPU

Run `OpenNR_Bench.exe` with no arguments. It writes `report.txt` and `report.json` next to the executable, also when started from another folder.

- Every default shader is selected as the plugin selects it, by GPU vendor and the LinAlg matrix shapes the GPU supports, separately for FP16 and INT8. NVIDIA uses its W8A8 32x32x32 shader and its INT8 BQ64 attention shader. Focal attention uses flash_attn_focal_i8.cso on Intel and flash_attn_focal_i8_nvidia.cso on NVIDIA when I8 8x32x16 is supported; otherwise, and on AMD and other GPUs, it uses flash_attn_focal_i8_portable.cso. --portable forces the portable shaders, including focal. The final summary lists the plugin default and the A/B best for each category.
- The A/B suite compares the vendor focal shader with the portable focal shader at 540p and 720p and names the winner.
- The synthetic timeline runs at 540p and at 720p. Each resolution prints category tables for the baseline set, the A/B winner set, and focal attention with the baseline set and with the accepted A/B winner set.
- Warm-up: about 1.5 s of sustained GPU load before the first element, and each element warms up for at least 150 ms of GPU work. The table shows the minimum next to the median, and an element whose median is more than 1.20x its minimum is marked `*spread`.
- The end of the report has a final summary: version, GPU, driver, OS, default and best shaders per category including focal, correctness totals, and where to send the report.
