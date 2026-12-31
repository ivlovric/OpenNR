# OpenNR_dlssd.dll: DLSS Ray Reconstruction provider (Neural KPCN / A-SVGF / ReLAX denoiser).
# Built from the root CMakeLists.txt (option OPENNR_BUILD_DLSSD, default ON).
# Uses the headers configured by the root project: DXC, AGILITY_INC, FFX_INC, NGX_INC.
# The NVIDIA NGX headers are LicenseRef-NvidiaProprietary and are not kept in this repository.
# With NGX_INC empty (the default) they are downloaded from NVIDIA's official public DLSS SDK repository
# into the build tree; -DNGX_INC=<path-to-NVIDIA-DLSS-include> uses a local copy instead.
if(NOT NGX_INC)
  set(OPENNR_NGX_COMMIT "9981c6350dc58c0ce21f024fd65e31e851c31689") # NVIDIA/DLSS main, v310.9.16
  set(OPENNR_NGX_DIR "${CMAKE_BINARY_DIR}/_deps/ngx")
  file(MAKE_DIRECTORY "${OPENNR_NGX_DIR}")
  set(OPENNR_NGX_FILES nvsdk_ngx_defs.h nvsdk_ngx_params.h)
  set(OPENNR_NGX_HASH_nvsdk_ngx_defs.h "EA23F33497CD274860D1C25A97644FCE807DCB0037C594547203343103FAD03E")
  set(OPENNR_NGX_HASH_nvsdk_ngx_params.h "943BC8CC5CDAE03B6303016FBAD3183636F2335AE27A2D18776798C3B4EFABBC")
  foreach(_ngx_file IN LISTS OPENNR_NGX_FILES)
    set(_ngx_dst "${OPENNR_NGX_DIR}/${_ngx_file}")
    set(_ngx_ok FALSE)
    if(EXISTS "${_ngx_dst}")
      file(SHA256 "${_ngx_dst}" _ngx_have)
      string(TOUPPER "${_ngx_have}" _ngx_have)
      if(_ngx_have STREQUAL OPENNR_NGX_HASH_${_ngx_file})
        set(_ngx_ok TRUE)
      endif()
    endif()
    if(NOT _ngx_ok)
      file(DOWNLOAD "https://raw.githubusercontent.com/NVIDIA/DLSS/${OPENNR_NGX_COMMIT}/include/${_ngx_file}" "${_ngx_dst}"
           EXPECTED_HASH SHA256=${OPENNR_NGX_HASH_${_ngx_file}} TLS_VERIFY ON STATUS _ngx_status)
      list(GET _ngx_status 0 _ngx_code)
      if(NOT _ngx_code EQUAL 0)
        list(GET _ngx_status 1 _ngx_msg)
        file(REMOVE "${_ngx_dst}")
        message(FATAL_ERROR
          "Could not download the NVIDIA DLSS SDK header ${_ngx_file} from "
          "https://raw.githubusercontent.com/NVIDIA/DLSS/${OPENNR_NGX_COMMIT}/include/ (${_ngx_msg}). "
          "Pass -DNGX_INC=<path-to-NVIDIA-DLSS-include> to use a local copy of the NVIDIA DLSS SDK headers, "
          "or -DOPENNR_BUILD_DLSSD=OFF to skip OpenNR_dlssd.dll.")
      endif()
    endif()
  endforeach()
  set(NGX_INC "${OPENNR_NGX_DIR}")
  message(STATUS "OpenNR_dlssd: using NVIDIA/DLSS headers ${OPENNR_NGX_COMMIT} from ${OPENNR_NGX_DIR}")
else()
  foreach(_ngx_file IN ITEMS nvsdk_ngx_defs.h nvsdk_ngx_params.h)
    if(NOT EXISTS "${NGX_INC}/${_ngx_file}")
      message(FATAL_ERROR
        "NGX_INC='${NGX_INC}' does not contain ${_ngx_file}. "
        "Pass -DNGX_INC=<path-to-NVIDIA-DLSS-include>, leave NGX_INC empty to fetch the official NVIDIA/DLSS headers, "
        "or -DOPENNR_BUILD_DLSSD=OFF to skip OpenNR_dlssd.dll.")
    endif()
  endforeach()
endif()
set(SH ${CMAKE_CURRENT_SOURCE_DIR}/src/dlssd_stub.hlsl)
set(SHH ${CMAKE_CURRENT_BINARY_DIR}/dlssd_stub_shaders.h)
set(B ${CMAKE_CURRENT_BINARY_DIR})
add_custom_command(OUTPUT ${SHH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSDump -Vn g_CSDumpF -Fh ${B}/sh_dumpf.h ${SH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSDump -D DUMP_U -Vn g_CSDumpU -Fh ${B}/sh_dumpu.h ${SH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSDump -D DUMP_I -Vn g_CSDumpI -Fh ${B}/sh_dumpi.h ${SH}
  COMMAND ${DXC} -nologo -T cs_6_0 -O3 -E CSBlit -D BLIT -Vn g_CSBlit -Fh ${B}/sh_blit.h ${SH}
  COMMAND ${CMAKE_COMMAND} -DOUT=${SHH} -DDIR=${B} -P ${CMAKE_CURRENT_SOURCE_DIR}/cat_shaders.cmake
  DEPENDS ${SH})
add_library(OpenNR_dlssd SHARED src/dlssd_stub.cpp src/kpcn_v6.inc src/zt_denoise.inc ${SHH})
target_include_directories(OpenNR_dlssd BEFORE PRIVATE ${AGILITY_INC})
target_include_directories(OpenNR_dlssd PRIVATE ${B} ${CMAKE_CURRENT_SOURCE_DIR}/src ${NGX_INC} ${FFX_INC})
target_compile_definitions(OpenNR_dlssd PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
target_compile_options(OpenNR_dlssd PRIVATE /EHa /W3)
target_link_libraries(OpenNR_dlssd PRIVATE d3d12 dxgi dxguid)
set_target_properties(OpenNR_dlssd PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/$<CONFIG>)
# Offline test of the EXR writer (no GPU)
add_executable(exr_selftest test/exr_selftest.cpp)
target_include_directories(exr_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(exr_selftest PRIVATE _CRT_SECURE_NO_WARNINGS)
# Offline smoke test of the dll (WARP by default): fake RR parameter block + fake G-buffer
add_executable(stub_smoke test/stub_smoke.cpp)
target_include_directories(stub_smoke PRIVATE ${NGX_INC})
target_compile_definitions(stub_smoke PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(stub_smoke PRIVATE d3d12 dxgi)

# [relax 2026-12-13] ReLAX real-frame harness
add_executable(relax_parity test/relax_parity.cpp)
target_include_directories(relax_parity PRIVATE ${NGX_INC})
target_compile_definitions(relax_parity PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(relax_parity PRIVATE d3d12 dxgi)
