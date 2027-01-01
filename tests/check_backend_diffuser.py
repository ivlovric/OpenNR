#!/usr/bin/env python3
"""CPU regression tests for the active backend display and SM 6.10 Diffuser gating.
usage: python tests/check_backend_diffuser.py backend|diffuser [source-root]"""
import os, pathlib, re, subprocess, sys

HERE=pathlib.Path(__file__).resolve().parent
REPO=HERE.parent
sys.path.insert(0,str(HERE))
import opennr_paths as OP
from check_capture_ui import block, strip_comments

fail=0
def check(ok,msg):
 global fail
 if not ok:
  fail+=1
  print("FAIL",msg)

def get(s,start):
 s=strip_comments(s)
 # Skip forward declarations and default arguments when locating the function body.
 pos=0
 while True:
  a=s.find(start,pos)
  if a<0: raise ValueError("missing source: "+start)
  depth=0; opened=False
  for j in range(a,len(s)):
   c=s[j]
   if c=='(': depth+=1; opened=True
   elif c==')': depth-=1
   elif c==';' and depth==0:
    pos=j+1; break
   elif c=='{' and depth==0:
    return block(s[j:], "{") and s[a:j]+block(s[j:], "{")
  else:
   raise ValueError("unterminated source: "+start)

def compile_run(name,code,args=()):
 out=pathlib.Path(OP.tmp_dir(name))
 src=out/(name+".cpp")
 exe=out/(name+".exe")
 src.write_text(code,encoding="utf-8")
 if exe.exists(): exe.unlink()
 vc=REPO/"tools"/"opennr_vcvars.bat"
 lines=["@echo off",f'call "{vc}" >nul || exit /b 1',f'cd /d "{out}"',
        f'cl /nologo /EHsc /std:c++20 /I"{SOURCE/"src"}" /I"{REPO/"src"}" "{src}" /Fe:"{exe}"']
 bat=out/"build.bat"
 bat.write_bytes(("\r\n".join(lines)+"\r\n").encode())
 env=os.environ.copy(); env["TEMP"]=env["TMP"]=str(out)
 r=subprocess.run(["cmd","/c",str(bat)],cwd=out,env=env)
 if r.returncode or not exe.exists():
  check(False,name+" build failed"); return
 r=subprocess.run([str(exe),*args],cwd=out,env=env)
 check(r.returncode==0,name+" execution")

COMMON=r'''#include <cstdio>
#include <cstring>
#include <string>
#include <map>
#include <set>
#include <mutex>
#include "linalg_notice.h"
static int fails=0;
static void C(bool ok,const char* s){if(!ok){std::printf("FAIL %s\n",s);fails++;}}
'''

def backend(rd):
 p=strip_comments(rd("src/opennr_provider.cpp"))
 ui=get(p,"static void DrawTab(")
 check("kBackends" not in p,"legacy selectable backend list is removed")
 check('"Backend", s.backend' not in p and 'GetInt(g_plugin, "Backend"' not in p,"legacy Backend setting is no longer read or saved")
 for text in re.findall(r'a->(?:Text\w*|Combo|Checkbox|ItemTooltip|Button)\s*\(([^;]*)',ui):
  check(not re.search(r'DirectML|ONNX Runtime',text,re.I),"menu exposes DirectML/ONNX Runtime: "+text[:160])
 check('Combo("Backend"' not in ui, "no Backend combo is drawn")
 load=get(p,"static bool LinalgLoadStepLocked(")
 check("c->activeBackend = usedSm610 ? AB_SM610 : AB_CS62;" in load,"loaded model records native or fallback backend")
 status_start=ui.find('const int actual = c->hlActive.load()')
 check(status_start>=0 and "c->activeBackend.load()" in ui[status_start:status_start+300],"status panel uses the same actual backend")
 code=COMMON+r'''
int main(){
 const int states[]={AB_NONE,AB_SM610,AB_CS62,AB_HLSL,AB_LEGACY};
 C(std::string(BackendLabel(AB_SM610,true,false,false))=="LinAlg SM 6.10","SM 6.10 label");
 C(std::string(BackendLabel(AB_CS62,true,false,false)).find("cs_6_2 fallback")!=std::string::npos,"fallback label");
 C(std::string(BackendLabel(AB_HLSL,true,false,false))=="HLSL (lag 0)","HLSL label");
 for(int s:states)for(int e=0;e<2;e++)for(int b=0;b<2;b++)for(int l=0;l<2;l++){
  std::string v=BackendLabel(s,e!=0,b!=0,l!=0);
  C(v.size()<=24,"backend label fits the menu");
  C(v.find("DirectML")==std::string::npos && v.find("ONNX")==std::string::npos,"no DirectML label");
  if(!e&&!b) C(v=="Not running","disabled network reports not running");
  if(b) C(v=="Diffuser unavailable","blocked diffuser label");
 }
 C(std::string(BackendLabel(AB_NONE,true,false,true))=="Loading...","loading label");
 return fails?1:0;
}'''
 compile_run("backend_ui",code)

def diffuser(rd):
 p=strip_comments(rd("src/opennr_provider.cpp"))
 la=strip_comments(rd("src/linalg_inproc.h"))
 eng=strip_comments(rd("src/diffuser_engine.h"))
 ui=get(p,"static void DrawTab(")
 check(re.search(r'if \(diffBlockedAtStart\)\s*\{\s*bool off = false;.*?a->Disabled\(true\);\s*a->Checkbox\("Enabled", &off\);\s*a->Disabled\(false\);',ui,re.S) is not None,
       "Enabled is greyed out and unchecked for an unavailable Diffuser")
 check("disabledNets[i] =" in ui and "disabledNets.get()" in ui and "!disabledNets[v]" in ui,"unavailable Diffuser entries cannot be selected")
 check("if (diffBlocked) a->Disabled(true);" in ui,"Diffuser controls are greyed out")
 check("LinAlgDiffuserNotice(" in ui,"Diffuser notice is displayed")
 check("if (DiffuserBlockedForContext(c, Selected(st))) st.enabled = false;" in p,"dispatch blocks saved or externally enabled Diffusers")
 load=get(p,"static bool LoadStepLocked(")
 check("if (DiffuserBlockedForContext(c, m))" in load,"runtime load is blocked")
 step=get(p,"static void NetStep(")
 check("if (DiffuserBlockedForContext(c, m)) return;" in step,"runtime execution is blocked")
 worker=get(p,"static void OrtThread(")
 check("!st.enabled || !m || diffBlocked" in worker,"worker unloads blocked Diffuser")

 internal=get(la,"static bool LoadNetInternal(")
 gate=internal.find("if (!g_st.hasSm610)")
 dload=internal.find("N->diff->Load(")
 check(gate>=0 and dload>=0 and gate<dload,"in-process runtime rejects unsupported Diffuser before loading")
 run=get(la,"static bool Run(")
 check("!g_st.hasSm610 || !N.diff || !N.diff->useSm610" in run,"in-process runtime rejects unsupported Diffuser before execution")
 check("plan_plain" in la,"Enhancer fallback remains available")

eload=None
def diffuser2(rd):
 eng=strip_comments(rd("src/diffuser_engine.h"))
 eload=get(eng,"bool Load(ID3D12Device* dev,")
 check("if (!wantSm610) { err = kDiffuserSm610Required; return false; }" in eload,"Diffuser engine refuses loading without SM 6.10")
 check("if (!useW8A8 && !baseLinIsSm610) {" in eload and 'mkPso("cso_cs62\\\\", "linear_64x64.cso", pLin64)' in eload or
       "if (!useW8A8 && !baseLinIsSm610) {" in eload,"linear kernel failure is checked")

 # Extract actual execution guards and compile them with mock engines.
 guards=[]
 for name in ("SnapshotInputs","RunChunkedAsync","RunChunked","SetResolution"):
  b=get(eng,"bool "+name+"(")
  body=b.index(") {")+3
  first=b[body:].lstrip().splitlines()[0].strip()
  check(first=="if (!useSm610) return false;",name+" refuses execution without SM 6.10")
  guards.append((name,first))

 la=strip_comments(rd("src/linalg_inproc.h"))
 support=get(la,"static bool SupportsDiffuser(")
 query=get(la,"static bool QueryDiffuserDevice(")
 device=get(la,"static bool DeviceSupportsDiffuser(")
 gate=get(strip_comments(rd("src/opennr_provider.cpp")),"static bool DiffuserBlockedForContext(")

 loadguard=re.search(r'if \(!wantSm610\) \{ err = kDiffuserSm610Required; return false; \}',eload)
 linearguard=get(eload,"if (!useW8A8 && !baseLinIsSm610) {")

 code=COMMON+r'''
typedef long HRESULT;
#define SUCCEEDED(x) ((x)>=0)
#define D3D12_FEATURE_SHADER_MODEL 1
#define D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT 2
typedef int D3D_SHADER_MODEL;
struct D3D12_FEATURE_DATA_SHADER_MODEL { int HighestShaderModel; };
struct D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT { unsigned LinearAlgebraTier; };
struct ID3D12Device {
 int sm=0x6A; unsigned tier=16; bool smOk=true,laOk=true;
 HRESULT CheckFeatureSupport(int f,void* d,size_t){
  if(f==1){static_cast<D3D12_FEATURE_DATA_SHADER_MODEL*>(d)->HighestShaderModel=sm;return smOk?0:-1;}
  static_cast<D3D12_FEATURE_DATA_LINEAR_ALGEBRA_SUPPORT*>(d)->LinearAlgebraTier=tier;return laOk?0:-1;
 }
};
static bool forced=false;
static unsigned GetEnvironmentVariableA(const char*,char* b,unsigned){b[0]=forced?'1':0;return forced?1:0;}
static std::mutex g_diffCapsMx;
static std::map<ID3D12Device*,bool> g_diffDeviceCaps;
''' + support+"\n"+query+"\n"+device+r'''
static bool shaderMissing=false;
namespace inproc_linalg {
 bool DeviceSupportsDiffuser(ID3D12Device* d){return ::DeviceSupportsDiffuser(d);}
 bool DiffuserShaderUnavailable(const std::wstring&){return shaderMissing;}
}
struct Ptr { ID3D12Device* p; ID3D12Device* Get(){return p;} explicit operator bool() const {return p!=nullptr;} };
struct Ort { Ptr nat; };
struct Ctx { Ort* ort; Ptr dev; };
struct ModelFile { bool isDiffuser; std::wstring path; };
''' + gate+r'''
static const char* const kDiffuserSm610Required="Diffuser requires SM 6.10 LinAlg";
struct Engine {
 bool useSm610=false;
 bool Load(bool wantSm610,std::string& err){
  '''+(loadguard.group(0) if loadguard else "")+r'''
  return true;
 }
 bool Linear(bool useW8A8,bool baseLinIsSm610,std::string& err){
  auto checkCancel=[](){return false;};
  '''+linearguard+r'''
  return true;
 }
 '''+"\n".join(f"bool {n}(){{ {g} return true; }}" for n,g in guards)+r'''
};
int main(){
 ID3D12Device ok,tier0,old,noSm,noLa;
 tier0.tier=0; old.sm=0x68; noSm.smOk=false; noLa.laOk=false;
 ModelFile diff{true,L"diffuser"},enh{false,L"enhancer"};
 for(auto* d:{&ok,&tier0,&old,&noSm,&noLa}){
  Ctx c{nullptr,{d}};
  C(DiffuserBlockedForContext(&c,&diff)==(d!=&ok),"device capability controls Diffuser");
  C(!DiffuserBlockedForContext(&c,&enh),"Enhancer remains available");
 }
 Ctx good{nullptr,{&ok}};
 shaderMissing=true;
 C(DiffuserBlockedForContext(&good,&diff),"missing SM 6.10 shaders block Diffuser");
 C(!DiffuserBlockedForContext(&good,&enh),"missing Diffuser shaders do not block Enhancer");
 ID3D12Device forceDev; forced=true;
 C(!DeviceSupportsDiffuser(&forceDev),"forced HLSL does not enable Diffuser"); forced=false;

 Engine e; std::string err;
 C(!e.Load(false,err)&&err==kDiffuserSm610Required,"engine load rejected");
 C(!e.Linear(false,false,err),"cs_6_2 linear kernels rejected");
 C(e.Linear(true,false,err)&&e.Linear(false,true,err),"SM 6.10 linear kernels accepted");
 for(int on=0;on<2;on++){
  e.useSm610=on!=0;
  '''+"\n".join(f'C(e.{n}()==(on!=0),"{n} execution gate");' for n,_ in guards)+r'''
 }
 LinAlgUiStatus missing{true,0,true,false}, native{true,1,false,true}, enhFallback{true,1,true,true};
 C(DiffuserDeviceBlocked(missing),"UI knows device is unsupported");
 C(!DiffuserDeviceBlocked(native),"UI allows supported device");
 C(!DiffuserDeviceBlocked(enhFallback),"Enhancer fallback alone does not change device capability");
 C(LinAlgDiffuserNotice(missing,true)!=nullptr,"notice for unavailable Diffuser");
 C(LinAlgDiffuserNotice(native,true,true)!=nullptr,"notice for unavailable Diffuser shaders");
 return fails?1:0;
}'''
 compile_run("diffuser_gate",code)

SOURCE=REPO
def main():
 global SOURCE
 if len(sys.argv)<2 or sys.argv[1] not in ("backend","diffuser"):
  print(__doc__);return 2
 if len(sys.argv)>2: SOURCE=pathlib.Path(sys.argv[2])
 def rd(rel): return (SOURCE/rel).read_text(encoding="utf-8-sig")
 try:
  if sys.argv[1]=="backend": backend(rd)
  else:
   diffuser(rd); diffuser2(rd)
 except ValueError as e:
  check(False,str(e))
 print(("BACKEND" if sys.argv[1]=="backend" else "DIFFUSER_GATE"),"FAIL" if fail else "PASS")
 return 1 if fail else 0

if __name__=="__main__":
 sys.exit(main())
