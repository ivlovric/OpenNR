. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_enhancer_tool.ps1
# Regression [enhancer-tool]: CPU-only checks for tools/train_enhancer.py.
# 1) --export-only on a synthetic checkpoint writes weights.bin, vox_rgb_gate.bin and a .linalg descriptor
#    with the expected sizes and finite values.
# 2) Optional local check: if OPENNR_ENHANCER_V1_CKPT and OPENNR_ENHANCER_V1_PACKAGE are set, export the
#    released OpenNR Enhancer v1 checkpoint and compare weights.bin / vox_rgb_gate.bin with that package.
# 3) Two synthetic CPU training steps, --finetune resume, and --export end-to-end.
$ErrorActionPreference = 'Continue'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$repo = Split-Path -Parent $PSScriptRoot
$tool = Join-Path $repo 'tools\train_enhancer.py'
$work = Join-Path $repo 'tmp\enhancer_tool_test'
if (Test-Path $OpenNRTmp) { $work = (Join-Path $OpenNRTmp 'enhancer_tool_test') }
Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $work | Out-Null
$fail = 0
function Fail($m) { Write-Output "ENHANCER_TOOL FAIL: $m"; $script:fail = 1 }
function Pass($m) { Write-Output "PASS $m" }

@'
import os, sys
import torch
sys.path.insert(0, sys.argv[1])
import train_enhancer as T
work = sys.argv[2]
torch.manual_seed(0)
net = T.build_model()
ck = os.path.join(work, "synthetic.pt")
torch.save({"net": net.state_dict(), "cfg": T.CFG_V1, "step": 0, "model": "OpenNR Enhancer"}, ck)
print("synthetic", ck)
'@ | Set-Content -Encoding utf8 (Join-Path $work 'make_synth.py')
python (Join-Path $work 'make_synth.py') (Join-Path $repo 'tools') $work
if ($LASTEXITCODE -ne 0) { Fail 'could not create synthetic checkpoint' }

python $tool --export-only --ckpt (Join-Path $work 'synthetic.pt') --out (Join-Path $work 'syn_export') --name synth_enhancer --device cpu
if ($LASTEXITCODE -ne 0) { Fail 'synthetic --export-only failed' }

@'
import os, sys, struct
import numpy as np
pkg = sys.argv[1]
desc = sys.argv[2]
w = open(os.path.join(pkg, "weights.bin"), "rb").read()
g = open(os.path.join(pkg, "vox_rgb_gate.bin"), "rb").read()
assert len(w) == 1406684, len(w)
assert len(g) == 15764, len(g)
assert g[:4] == b"VRG1"
ver, n, _ = struct.unpack_from("<III", g, 4)
assert ver == 1 and n == 3937, (ver, n)
gf = np.frombuffer(g, dtype="<f4", offset=16)
assert np.isfinite(gf).all()
# weights.bin mixes FP16 conv tiles and FP32 records, so finiteness is checked on the checkpoint tensors.
txt = open(desc, encoding="utf-8").read()
assert "plan=" in txt and "vox_rgb_gate=vox_rgb_gate.bin" in txt, txt
assert "D:\\" not in txt and (-join [char[]]@(82, 50, 55)) not in txt
print("sizes", len(w), len(g), "finite ok")
'@ | Set-Content -Encoding utf8 (Join-Path $work 'check_export.py')
@'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = ck["net"] if isinstance(ck, dict) and "net" in ck else ck
bad = [k for k, v in sd.items() if torch.is_tensor(v) and not torch.isfinite(v.float()).all()]
assert not bad, bad
print("checkpoint tensors finite", len(sd))
'@ | Set-Content -Encoding utf8 (Join-Path $work 'check_finite.py')
python (Join-Path $work 'check_finite.py') (Join-Path $work 'synthetic.pt')
if ($LASTEXITCODE -ne 0) { Fail 'synthetic checkpoint has non-finite values' } else { Pass 'synthetic checkpoint tensors are finite' }

python (Join-Path $work 'check_export.py') (Join-Path $work 'syn_export\linalg\synth_enhancer') (Join-Path $work 'syn_export\public\synth_enhancer.linalg')
if ($LASTEXITCODE -ne 0) { Fail 'synthetic export contents invalid' } else { Pass 'synthetic --export-only sizes and finite values' }

if ($env:OPENNR_ENHANCER_V1_CKPT -and $env:OPENNR_ENHANCER_V1_PACKAGE) {
  python $tool --export-only --ckpt $env:OPENNR_ENHANCER_V1_CKPT --out (Join-Path $work 'v1_export') --name opennr_enhancer_v1 --template $env:OPENNR_ENHANCER_V1_PACKAGE --device cpu
  if ($LASTEXITCODE -ne 0) { Fail 'v1 --export-only failed' }
  $vw = Join-Path $work 'v1_export\linalg\opennr_enhancer_v1\weights.bin'
  $vg = Join-Path $work 'v1_export\linalg\opennr_enhancer_v1\vox_rgb_gate.bin'
  $rw = Join-Path $env:OPENNR_ENHANCER_V1_PACKAGE 'weights.bin'
  $rg = Join-Path $env:OPENNR_ENHANCER_V1_PACKAGE 'vox_rgb_gate.bin'
  if ((Get-FileHash $vw).Hash -ne (Get-FileHash $rw).Hash) { Fail 'v1 weights.bin differs from shipped package' } else { Pass 'v1 weights.bin byte-identical to shipped package' }
  if ((Get-FileHash $vg).Hash -ne (Get-FileHash $rg).Hash) { Fail 'v1 vox_rgb_gate.bin differs from shipped package' } else { Pass 'v1 vox_rgb_gate.bin byte-identical to shipped package' }
  $pkg = Join-Path $work 'v1_export\linalg\opennr_enhancer_v1'
  $ship = $env:OPENNR_ENHANCER_V1_PACKAGE
  $shaderDiff = 0
  Get-ChildItem -Recurse -File $ship | Where-Object { $_.Name -ne 'model_info.json' } | ForEach-Object {
    $rel = $_.FullName.Substring($ship.Length)
    $o = Join-Path $pkg $rel
    if (-not (Test-Path $o) -or (Get-FileHash $_.FullName).Hash -ne (Get-FileHash $o).Hash) { $shaderDiff++; Write-Output "DIFF $rel" }
  }
  if ($shaderDiff) { Fail "v1 package files differ ($shaderDiff)" } else { Pass 'v1 template files (plans, shaders, io layout) copied unchanged' }
} else {
  Write-Output 'SKIP local v1 checkpoint comparison (set OPENNR_ENHANCER_V1_CKPT and OPENNR_ENHANCER_V1_PACKAGE)'
}

@'
import os, sys
import numpy as np
root = sys.argv[1]
rng = np.random.default_rng(0)
for s in range(3):
    d = os.path.join(root, "seq%d" % s)
    os.makedirs(d, exist_ok=True)
    H = W = 64
    for i in range(6):
        rgb = (rng.random((H, W, 3)).astype(np.float32) * 0.6)
        tgt = np.clip(rgb * 1.1 + 0.02, 0, 1).astype(np.float32)
        depth = (rng.random((H, W)).astype(np.float32) * 0.5)
        mv = np.zeros((H, W, 2), np.float32)
        vox = rng.random((H // 8, W // 8, 9)).astype(np.float32)
        np.save(os.path.join(d, "%04d_rgb.npy" % i), rgb)
        np.save(os.path.join(d, "%04d_target.npy" % i), tgt)
        np.save(os.path.join(d, "%04d_depth.npy" % i), depth)
        np.save(os.path.join(d, "%04d_mv.npy" % i), mv)
        np.save(os.path.join(d, "%04d_vox.npy" % i), vox)
print("dataset ok")
'@ | Set-Content -Encoding utf8 (Join-Path $work 'make_data.py')
python (Join-Path $work 'make_data.py') (Join-Path $work 'data')
python $tool --data (Join-Path $work 'data') --out (Join-Path $work 'scratch') --device cpu --steps 2 --crop 64 --seq-len 3 --log-every 1 --warmup 1
if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $work 'scratch\ckpt_last.pt'))) { Fail '2-step CPU training failed' } else { Pass '2 synthetic CPU training steps' }

python $tool --data (Join-Path $work 'data') --out (Join-Path $work 'ft') --device cpu --steps 2 --crop 64 --seq-len 3 --log-every 1 --warmup 1 --finetune (Join-Path $work 'scratch\ckpt_last.pt') --export (Join-Path $work 'ft_export') --name ft_enhancer
if ($LASTEXITCODE -ne 0) { Fail 'finetune + export failed' }
python (Join-Path $work 'check_export.py') (Join-Path $work 'ft_export\linalg\ft_enhancer') (Join-Path $work 'ft_export\public\ft_enhancer.linalg')
if ($LASTEXITCODE -ne 0) { Fail 'finetune export contents invalid' } else { Pass 'finetune resume and --export end-to-end' }

@'
import sys
sys.path.insert(0, sys.argv[1])
import train_enhancer as T
net, cfg, step, missing, unexpected = T.load_model_from_checkpoint(sys.argv[2])
print("resume keys missing", len(missing), "unexpected", len(unexpected), "step", step)
assert not missing and not unexpected
'@ | Set-Content -Encoding utf8 (Join-Path $work 'check_keys.py')
python (Join-Path $work 'check_keys.py') (Join-Path $repo 'tools') (Join-Path $work 'ft\ckpt_last.pt')
if ($LASTEXITCODE -ne 0) { Fail 'saved checkpoint does not reload strictly' } else { Pass 'saved checkpoint reloads with 0 missing / 0 unexpected' }

Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
if ($fail) { exit 1 }
Write-Output 'ENHANCER_TOOL PASS'
exit 0
