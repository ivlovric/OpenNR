cmake_minimum_required(VERSION 3.20)
project(OpenNRProvider C CXX ASM_MASM)
# [static-crt 2026-12-31] Link the static MSVC runtime (/MT) into every target, so OpenNR.dll, OpenNR_dlssd.dll and the
# host processes never load MSVCP140/VCRUNTIME140/api-ms-win-crt-* that a game may ship in an old version (old msvcp140 +
# new-VS std::mutex in DllMain crashed with LoadLibrary error 1114 / access violation). See tests/check_static_crt.py.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(CMAKE_CXX_STANDARD 20)
# Third-party headers and libraries are vendored in deps/ so a fresh clone builds with no external paths.
# Exception: the NVIDIA NGX headers (LicenseRef-NvidiaProprietary) are not redistributed; see dlssd/CMakeLists.txt.
# Each cache variable may still be overridden to point at another copy.
set(OPENNR_DEPS ${CMAKE_CURRENT_SOURCE_DIR}/deps)
set(FFX_INC "${OPENNR_DEPS}/fidelityfx/api/include;${OPENNR_DEPS}/fidelityfx/upscalers/include" CACHE STRING "FidelityFX SDK v2 include roots (api/include;upscalers/include)")
set(ORT_INC "${OPENNR_DEPS}/onnxruntime/include" CACHE PATH "ONNX Runtime C API headers")
set(DML_INC "${OPENNR_DEPS}/directml/include" CACHE PATH "DirectML headers")
set(OPTI_SDK "${OPENNR_DEPS}/optiscaler" CACHE PATH "OptiScaler plugin_sdk folder")
set(SL_INC "${OPENNR_DEPS}/streamline" CACHE PATH "Streamline headers (struct layouts only, nothing linked)")
set(NGX_INC "" CACHE PATH "NGX DLSS/DLSSD headers (OpenNR_dlssd). Empty = fetch the official NVIDIA/DLSS headers at configure time")
set(AGILITY_INC "${OPENNR_DEPS}/agility/include" CACHE PATH "Agility SDK 1.621 headers (LinAlg feature query)")
set(IMGUI_DIR "${OPENNR_DEPS}/imgui" CACHE PATH "ImGui")
set(DETOURS_INC "${OPENNR_DEPS}/detours/include" CACHE PATH "Detours")
set(DETOURS_LIB "${OPENNR_DEPS}/detours/lib/detours.lib" CACHE FILEPATH "Detours lib")
# dxc.exe: PATH first, then any installed Windows 10/11 SDK (newest first)
set(OPENNR_WINSDK_BINS "")
file(GLOB OPENNR_WINSDK_BINS "C:/Program Files (x86)/Windows Kits/10/bin/*/x64")
list(SORT OPENNR_WINSDK_BINS ORDER DESCENDING)
find_program(DXC dxc.exe HINTS ${OPENNR_WINSDK_BINS})
if(NOT DXC)
  message(FATAL_ERROR "dxc.exe not found. Install the Windows 11 SDK or put dxc.exe on PATH (or pass -DDXC=<path to dxc.exe>).")
endif()
set(SH ${CMAKE_CURRENT_SOURCE_DIR}/src/opennr.hlsl)
set(SHH ${CMAKE_CURRENT_BINARY_DIR}/opennr_shaders.h)
add_custom_command(OUTPUT ${SHH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSCopy -Vn g_CSCopy -Fh ${CMAKE_CURRENT_BINARY_DIR}/sh_copy.h ${SH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSPack -Vn g_CSPack -Fh ${CMAKE_CURRENT_BINARY_DIR}/sh_pack.h ${SH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSApply -Vn g_CSApply -Fh ${CMAKE_CURRENT_BINARY_DIR}/sh_apply.h ${SH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSFormDisp -Vn g_CSFormDisp -Fh ${CMAKE_CURRENT_BINARY_DIR}/sh_formdisp.h ${SH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSHist -Vn g_CSHist -Fh ${CMAKE_CURRENT_BINARY_DIR}/sh_hist.h ${SH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSFinal -Vn g_CSFinal -Fh ${CMAKE_CURRENT_BINARY_DIR}/sh_final.h ${SH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSGen -Vn g_CSGen -Fh ${CMAKE_CURRENT_BINARY_DIR}/sh_gen.h ${SH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSGenCopy -Vn g_CSGenCopy -Fh ${CMAKE_CURRENT_BINARY_DIR}/sh_gencopy.h ${SH}
  COMMAND ${CMAKE_COMMAND} -DOUT=${SHH} -DDIR=${CMAKE_CURRENT_BINARY_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/cat_shaders.cmake
  DEPENDS ${SH} ${CMAKE_CURRENT_SOURCE_DIR}/src/font_table.hlsl)
set(VSH ${CMAKE_CURRENT_SOURCE_DIR}/src/vox_probe.hlsl)
set(VSHH ${CMAKE_CURRENT_BINARY_DIR}/vox_shaders.h)
set(VOX_ENTRIES Clear Zero Hist1 Select1 Hist2 Select2 Write Resolve Occupancy Trace Temporal0 Filter PostFilter PoseAcc PoseSolve DbgClear DbgView DbgSplat DbgFrustum GClear GInsert GResolve GBudget GGridClear GGridInsert GTrace)
set(VOX_CMDS "")
string(REPLACE ";" "," VOX_ENTRIES_CSV "${VOX_ENTRIES}")
foreach(e ${VOX_ENTRIES})
  list(APPEND VOX_CMDS COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CS${e} -Vn g_VP_${e} -Fh ${CMAKE_CURRENT_BINARY_DIR}/vp_${e}.h ${VSH})
endforeach()
add_custom_command(OUTPUT ${VSHH}
  ${VOX_CMDS}
  COMMAND ${CMAKE_COMMAND} -DOUT=${VSHH} -DDIR=${CMAKE_CURRENT_BINARY_DIR} -DENTRIES=${VOX_ENTRIES_CSV} -P ${CMAKE_CURRENT_SOURCE_DIR}/cat_vox_shaders.cmake
  DEPENDS ${VSH})
# [capture] RT-pair capture shaders + EXR writer (from the RTPairCapture add-on)
set(CSH ${CMAKE_CURRENT_SOURCE_DIR}/src/capture.hlsl)
set(CSHH ${CMAKE_CURRENT_BINARY_DIR}/capture_shaders.h)
add_custom_command(OUTPUT ${CSHH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSCapAcc -Vn g_CSCapAcc -Fh ${CMAKE_CURRENT_BINARY_DIR}/cap_acc.h ${CSH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSCapSum -Vn g_CSCapSum -Fh ${CMAKE_CURRENT_BINARY_DIR}/cap_sum.h ${CSH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSCapOut -Vn g_CSCapOut -Fh ${CMAKE_CURRENT_BINARY_DIR}/cap_out.h ${CSH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSCapGb -Vn g_CSCapGb -Fh ${CMAKE_CURRENT_BINARY_DIR}/cap_gb.h ${CMAKE_CURRENT_SOURCE_DIR}/src/capture_gb.hlsl
  COMMAND ${CMAKE_COMMAND} -DOUT=${CSHH} -DDIR=${CMAKE_CURRENT_BINARY_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/cat_cap_shaders.cmake
  DEPENDS ${CSH} ${CMAKE_CURRENT_SOURCE_DIR}/src/capture_gb.hlsl)
# [genstyle] generative style mode shaders
set(GSH ${CMAKE_CURRENT_SOURCE_DIR}/src/gen_style.hlsl)
set(GSHH ${CMAKE_CURRENT_BINARY_DIR}/gen_style_shaders.h)
add_custom_command(OUTPUT ${GSHH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSStyleDown -Vn g_CSStyleDown -Fh ${CMAKE_CURRENT_BINARY_DIR}/gs_down.h ${GSH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSStyleWarp -Vn g_CSStyleWarp -Fh ${CMAKE_CURRENT_BINARY_DIR}/gs_warp.h ${GSH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSStyleApply -Vn g_CSStyleApply -Fh ${CMAKE_CURRENT_BINARY_DIR}/gs_apply.h ${GSH}
  COMMAND ${CMAKE_COMMAND} -DOUT=${GSHH} -DDIR=${CMAKE_CURRENT_BINARY_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/cat_style_shaders.cmake
  DEPENDS ${GSH} ${CMAKE_CURRENT_SOURCE_DIR}/src/font_table.hlsl)
# [standalone] depth-guided pyramidal Optical Flow MV shaders (cs_6_2)
set(OFSH ${CMAKE_CURRENT_SOURCE_DIR}/src/standalone/optical_flow_mv.hlsl)
set(OF_HDRS
  ${CMAKE_CURRENT_BINARY_DIR}/of_down0.h
  ${CMAKE_CURRENT_BINARY_DIR}/of_down2.h
  ${CMAKE_CURRENT_BINARY_DIR}/of_match.h
  ${CMAKE_CURRENT_BINARY_DIR}/of_smooth.h
  ${CMAKE_CURRENT_BINARY_DIR}/of_upsample.h)
add_custom_command(OUTPUT ${OF_HDRS}
  COMMAND ${DXC} -nologo -T cs_6_2 -O3 -E CSOFDown0 -Vn g_CSOFDown0 -Fh ${CMAKE_CURRENT_BINARY_DIR}/of_down0.h ${OFSH}
  COMMAND ${DXC} -nologo -T cs_6_2 -O3 -E CSOFDown2 -Vn g_CSOFDown2 -Fh ${CMAKE_CURRENT_BINARY_DIR}/of_down2.h ${OFSH}
  COMMAND ${DXC} -nologo -T cs_6_2 -O3 -E CSOFMatch -Vn g_CSOFMatch -Fh ${CMAKE_CURRENT_BINARY_DIR}/of_match.h ${OFSH}
  COMMAND ${DXC} -nologo -T cs_6_2 -O3 -E CSOFSmooth -Vn g_CSOFSmooth -Fh ${CMAKE_CURRENT_BINARY_DIR}/of_smooth.h ${OFSH}
  COMMAND ${DXC} -nologo -T cs_6_2 -O3 -E CSOFUpsample -Vn g_CSOFUpsample -Fh ${CMAKE_CURRENT_BINARY_DIR}/of_upsample.h ${OFSH}
  DEPENDS ${OFSH})
# [vox_rgb_gate] direct vox9 RGB bounce branch shaders (cs_6_2)
set(VRGSH ${CMAKE_CURRENT_SOURCE_DIR}/src/vox_rgb_gate.hlsl)
set(VRG_HDRS
  ${CMAKE_CURRENT_BINARY_DIR}/vrg_pre.h
  ${CMAKE_CURRENT_BINARY_DIR}/vrg_conv1.h
  ${CMAKE_CURRENT_BINARY_DIR}/vrg_conv2.h
  ${CMAKE_CURRENT_BINARY_DIR}/vrg_apply.h
  ${CMAKE_CURRENT_BINARY_DIR}/vrg_hph.h
  ${CMAKE_CURRENT_BINARY_DIR}/vrg_hpv.h)
add_custom_command(OUTPUT ${VRG_HDRS}
  COMMAND ${DXC} -nologo -T cs_6_2 -enable-16bit-types -O3 -E CSVrgPre -Vn g_CSVrgPre -Fh ${CMAKE_CURRENT_BINARY_DIR}/vrg_pre.h ${VRGSH}
  COMMAND ${DXC} -nologo -T cs_6_2 -enable-16bit-types -O3 -E CSVrgConv1 -Vn g_CSVrgConv1 -Fh ${CMAKE_CURRENT_BINARY_DIR}/vrg_conv1.h ${VRGSH}
  COMMAND ${DXC} -nologo -T cs_6_2 -enable-16bit-types -O3 -E CSVrgConv2Out -Vn g_CSVrgConv2Out -Fh ${CMAKE_CURRENT_BINARY_DIR}/vrg_conv2.h ${VRGSH}
  COMMAND ${DXC} -nologo -T cs_6_2 -enable-16bit-types -O3 -E CSVrgApply -Vn g_CSVrgApply -Fh ${CMAKE_CURRENT_BINARY_DIR}/vrg_apply.h ${VRGSH}
  COMMAND ${DXC} -nologo -T cs_6_2 -enable-16bit-types -O3 -E CSVrgHpH -Vn g_CSVrgHpH -Fh ${CMAKE_CURRENT_BINARY_DIR}/vrg_hph.h ${VRGSH}
  COMMAND ${DXC} -nologo -T cs_6_2 -enable-16bit-types -O3 -E CSVrgHpV -Vn g_CSVrgHpV -Fh ${CMAKE_CURRENT_BINARY_DIR}/vrg_hpv.h ${VRGSH}
  DEPENDS ${VRGSH})
set(STANDALONE_SRCS src/standalone/plugin_host.cpp src/standalone/depth_tracker.cpp src/standalone/optical_flow_mv.cpp ${OF_HDRS} src/standalone/dx12_standalone.cpp src/standalone/dx11_bridge.cpp src/standalone/proxy_entry.cpp src/standalone/proxy_stubs.asm src/standalone/opennr_unified.def ${IMGUI_DIR}/imgui.cpp ${IMGUI_DIR}/imgui_draw.cpp ${IMGUI_DIR}/imgui_tables.cpp ${IMGUI_DIR}/imgui_widgets.cpp ${IMGUI_DIR}/imgui_impl_win32.cpp ${IMGUI_DIR}/imgui_impl_dx11.cpp ${IMGUI_DIR}/imgui_impl_dx12.cpp)
add_library(OpenNR SHARED ${STANDALONE_SRCS} src/gen_style_impl.h src/gen_style_proto.h ${GSHH} src/opennr_provider.cpp src/linalg_inproc.h src/diffuser_engine.h src/onrp_runtime.h src/capture_impl.h src/sl_pose.h src/exr_write.cpp src/miniz.c src/vox_probe_host.h src/vox_stab.h ${SHH} ${VSHH} ${CSHH} ${VRG_HDRS})
target_include_directories(OpenNR BEFORE PRIVATE ${AGILITY_INC})
target_include_directories(OpenNR PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/standalone ${FFX_INC} ${ORT_INC} ${DML_INC} ${OPTI_SDK} ${SL_INC} ${IMGUI_DIR} ${DETOURS_INC})
target_compile_definitions(OpenNR PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
# [ver 2026-12-24] short git hash for the UI version banner (non-release builds): refreshed at configure time and before every OpenNR build
find_program(OPENNR_GIT_EXE git)
set(OPENNR_GIT_HEADER ${CMAKE_CURRENT_BINARY_DIR}/opennr_git.h)
if(OPENNR_GIT_EXE)
  add_custom_target(opennr_git_hash COMMAND ${CMAKE_COMMAND} -DGIT=${OPENNR_GIT_EXE} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${OPENNR_GIT_HEADER} -P ${CMAKE_CURRENT_SOURCE_DIR}/opennr_git.cmake)
  add_dependencies(OpenNR opennr_git_hash)
endif()
target_link_libraries(OpenNR PRIVATE d3d12 d3d11 dxgi dxguid ${DETOURS_LIB})
add_executable(opennr_smoke smoke/smoke.cpp)
target_include_directories(opennr_smoke PRIVATE ${FFX_INC})
target_compile_definitions(opennr_smoke PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_smoke PRIVATE d3d12 dxgi)
add_executable(opennr_stress smoke/stress.cpp)
target_include_directories(opennr_stress PRIVATE ${FFX_INC})
target_compile_definitions(opennr_stress PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_stress PRIVATE d3d12 dxgi)

add_executable(opennr_mvtest smoke/mvtest.cpp ${SHH})
target_include_directories(opennr_mvtest PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(opennr_mvtest PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_mvtest PRIVATE d3d12 dxgi)

add_executable(opennr_voxtest smoke/voxtest.cpp ${VSHH})
target_include_directories(opennr_voxtest PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(opennr_voxtest PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_voxtest PRIVATE d3d12 dxgi)

# [hdrvox] HDR voxel-write validation tool
add_executable(opennr_voxtest_hdr smoke/voxtest_hdr.cpp ${VSHH})
target_include_directories(opennr_voxtest_hdr PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(opennr_voxtest_hdr PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_voxtest_hdr PRIVATE d3d12 dxgi)

add_executable(opennr_hist_harness smoke/hist_harness.cpp)
target_include_directories(opennr_hist_harness PRIVATE ${FFX_INC})
target_compile_definitions(opennr_hist_harness PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_hist_harness PRIVATE d3d12 dxgi)
add_executable(opennr_hist_harness2 smoke/hist_harness2.cpp)
target_include_directories(opennr_hist_harness2 PRIVATE ${FFX_INC})
target_compile_definitions(opennr_hist_harness2 PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_hist_harness2 PRIVATE d3d12 dxgi)

add_executable(opennr_voxmemtest smoke/voxmemtest.cpp ${VSHH})
target_include_directories(opennr_voxmemtest PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(opennr_voxmemtest PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_voxmemtest PRIVATE d3d12 dxgi)

# [voxstab] stability / reset scenarios of the voxel memory
add_executable(opennr_voxmemtest_stab smoke/voxmemtest_stab.cpp ${VSHH})
target_include_directories(opennr_voxmemtest_stab PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(opennr_voxmemtest_stab PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_voxmemtest_stab PRIVATE d3d12 dxgi)

add_executable(opennr_gaussbench smoke/gaussbench.cpp ${VSHH})
target_include_directories(opennr_gaussbench PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(opennr_gaussbench PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_gaussbench PRIVATE d3d12 dxgi)
target_compile_options(opennr_gaussbench PRIVATE /openmp)

# [capture] offline capture smoke: synthetic moving scene through ffxDispatch, burst + pair to disk
add_executable(opennr_capsmoke smoke/capsmoke.cpp)
target_include_directories(opennr_capsmoke PRIVATE ${FFX_INC})
target_compile_definitions(opennr_capsmoke PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_capsmoke PRIVATE d3d12 dxgi)

# [hlsl] lag-0 HLSL backend: standalone D3D12 bench / parity harness (same src/onrp_runtime.h as the plugin)
add_executable(onrp_bench harness/onrp_bench.cpp src/onrp_runtime.h)
target_compile_definitions(onrp_bench PRIVATE _CRT_SECURE_NO_WARNINGS UNICODE _UNICODE)
target_link_libraries(onrp_bench PRIVATE d3d12 dxgi)

# [dmlhost 2026-11-28] ONNX Runtime + DirectML helper process (runtime\OpenNR_DmlHost.exe), see src/dml_host_proto.h
add_executable(OpenNR_DmlHost src/dml_host.cpp src/dml_host_proto.h)
target_include_directories(OpenNR_DmlHost PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${ORT_INC} ${DML_INC})
target_compile_definitions(OpenNR_DmlHost PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(OpenNR_DmlHost PRIVATE d3d12 dxgi dxguid version)
add_executable(OpenNR_DmlHost_ag620 src/dml_host.cpp src/dml_host_proto.h)
target_include_directories(OpenNR_DmlHost_ag620 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${ORT_INC} ${DML_INC})
target_compile_definitions(OpenNR_DmlHost_ag620 PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS OPENNR_HOST_AGILITY=620)
target_link_libraries(OpenNR_DmlHost_ag620 PRIVATE d3d12 dxgi dxguid version)

# [posecap 2026-12-02] pose capture smoke: fake sl.interposer.dll (IAT import like Cyberpunk2077.exe) + synthetic 3D benchmark path
add_library(fake_sl_interposer SHARED smoke/fake_sl_interposer.cpp)
set_target_properties(fake_sl_interposer PROPERTIES OUTPUT_NAME "sl.interposer")
target_include_directories(fake_sl_interposer PRIVATE ${SL_INC})
add_executable(opennr_posesmoke smoke/posesmoke.cpp)
target_include_directories(opennr_posesmoke PRIVATE ${FFX_INC} ${SL_INC})
target_compile_definitions(opennr_posesmoke PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_posesmoke PRIVATE d3d12 dxgi fake_sl_interposer)

# [linalg 2026-12-03] LinAlg helper process (runtime\OpenNR_LinAlgHost.exe, exports Agility 1.621 -> runtime\linalg_d3d12\D3D12Core.dll)
add_executable(OpenNR_LinAlgHost src/linalg_host.cpp src/dml_host_proto.h)
target_include_directories(OpenNR_LinAlgHost BEFORE PRIVATE ${AGILITY_INC} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(OpenNR_LinAlgHost PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(OpenNR_LinAlgHost PRIVATE d3d12 dxgi dxguid version)
# [linalg] game-like test client (NO Agility export: system D3D12Core, like a game EXE) for the helper protocol
add_executable(linalg_host_test smoke/linalg_host_test.cpp src/dml_host_proto.h)
target_include_directories(linalg_host_test BEFORE PRIVATE ${AGILITY_INC} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(linalg_host_test PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(linalg_host_test PRIVATE d3d12 dxgi dxguid)
# [switchfix] net switch / failed load / device-lost test for OpenNR_LinAlgHost.exe
add_executable(linalg_switch_test smoke/linalg_switch_test.cpp src/dml_host_proto.h)
target_include_directories(linalg_switch_test BEFORE PRIVATE ${AGILITY_INC} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(linalg_switch_test PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(linalg_switch_test PRIVATE d3d12 dxgi dxguid)
# [linalg] plugin smoke without the Agility export (smoke.cpp exports 620; a game does not)
add_executable(opennr_smoke_noag smoke/smoke_noag.cpp)
target_include_directories(opennr_smoke_noag PRIVATE ${FFX_INC})
target_compile_definitions(opennr_smoke_noag PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(opennr_smoke_noag PRIVATE d3d12 dxgi)

# [genstyle] standalone harness: captured CP sequence -> OpenNR.dll (bilinear chain, net off) -> shared memory -> sidecar -> HLSL composite
add_executable(gen_style_harness smoke/gen_style_harness.cpp)
target_include_directories(gen_style_harness PRIVATE ${FFX_INC} ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(gen_style_harness PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(gen_style_harness PRIVATE d3d12 dxgi)

# [dlssd] OpenNR_dlssd.dll: DLSS Ray Reconstruction provider (Neural KPCN / A-SVGF / ReLAX denoiser)
option(OPENNR_BUILD_DLSSD "Build OpenNR_dlssd.dll" ON)
if(OPENNR_BUILD_DLSSD)
  add_subdirectory(dlssd)
endif()
