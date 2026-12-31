$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$tmp = Join-Path $repo 'tmp'
if (!(Test-Path $tmp)) { New-Item -ItemType Directory -Path $tmp | Out-Null }
$exe = Join-Path $tmp 'gpu_vendor_and_shader_plan_test.exe'
$q = '"'
$cmd = 'call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul && ' +
       'cl /nologo /EHsc /std:c++17 /I' + $q + $repo + '\src' + $q + ' ' + $q + $PSScriptRoot + '\gpu_vendor_and_shader_plan_test.cpp' + $q +
       ' /Fe:' + $q + $exe + $q + ' /Fo:' + $q + $tmp + '\gpu_vendor_test.obj' + $q + ' dxgi.lib d3d12.lib'
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $exe $repo
exit $LASTEXITCODE
