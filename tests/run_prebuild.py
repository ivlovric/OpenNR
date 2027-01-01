#!/usr/bin/env python3
"""Standard OpenNR pre-build regression suite (CPU/static checks).

usage: python tests/run_prebuild.py [--package <dir-or-zip>] [--pkg <model-dir>] [--bench <dir-or-zip>]
GPU game-path checks remain separate (tests/run_game_path.ps1).
"""
import argparse, os, pathlib, subprocess, sys

HERE=pathlib.Path(__file__).resolve().parent
REPO=HERE.parent
sys.path.insert(0,str(HERE))
import opennr_paths as OP

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--package")
 ap.add_argument("--pkg")
 ap.add_argument("--bench")
 a=ap.parse_args()
 tmp=pathlib.Path(OP.TMP); tmp.mkdir(parents=True,exist_ok=True)
 env=os.environ.copy(); env["OPENNR_TMP"]=str(tmp); env["TEMP"]=env["TMP"]=str(tmp)
 if a.package: env["OPENNR_PACKAGE"]=a.package
 py=sys.executable
 ps=["powershell","-NoProfile","-NonInteractive","-ExecutionPolicy","Bypass","-File"]
 tests=[
  ("scratch_bounds",[py,"tests/scratch_bounds.py"]),
  ("zero_single_blocks",[py,"tests/check_zero_single_blocks.py"]+([a.pkg] if a.pkg else [])),
  ("taef_skip",[py,"tests/check_taef_skip.py"]),
  ("block_counts",[py,"tests/check_block_counts.py"]),
  ("model_discovery",[py,"tests/check_model_discovery.py"]+([a.package] if a.package else [])),
  ("config_cso",[py,"tests/check_config_cso.py"]+([a.pkg] if a.pkg else [])),
  ("v1_ui_naming",ps+["tests/run_v1_ui_naming.ps1"]),
  ("diffuser_gate",[py,"tests/check_backend_diffuser.py","diffuser"]),
  ("backend_ui",[py,"tests/check_backend_diffuser.py","backend"]),
  ("capture_ui",[py,"tests/check_capture_ui.py"]),
 ("public_dll_strings",[py,"tests/check_public_dll_strings.py"]+([a.package] if a.package else [])),
 ("public_names",[py,"tests/check_public_names.py"]+([a.package] if a.package else [])+([a.bench] if a.bench and str(a.bench).lower().endswith(".zip") else [])),
  ("defaults",[py,"tests/check_defaults.py"]),
("dlssd_output",[py,"tests/check_dlssd_output.py"]),
("log_volume",[py,"tests/check_log_volume.py"]),
  ("gpu_vendor_and_shader_plan",ps+["tests/run_gpu_vendor_and_shader_plan.ps1"]),
  ("nv_w8a8_bk64",ps+["tests/run_nv_w8a8_bk64.ps1"]),
 ]
 if (REPO/"tests"/"check_bench_bundle.py").exists() and a.bench:
  tests.append(("bench_bundle",[py,"tests/check_bench_bundle.py",a.bench]))
 failed=[]
 for name,cmd in tests:
  e=env.copy()
  if name=="config_cso":
   # Discovery is run separately above; avoid compiling the harness twice.
   e["OPENNR_SKIP_DISCOVERY"]="1"
  r=subprocess.run(cmd,cwd=REPO,env=e,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace")
  (tmp/f"prebuild_{name}.log").write_text(r.stdout,encoding="utf-8")
  print(f"{'PASS' if r.returncode==0 else 'FAIL'} {name}",flush=True)
  if r.returncode:
   failed.append(name)
   print("\n".join(r.stdout.splitlines()[-20:]),flush=True)
 print("PREBUILD", "FAIL: "+", ".join(failed) if failed else "PASS")
 return 1 if failed else 0

if __name__=="__main__":
 sys.exit(main())
