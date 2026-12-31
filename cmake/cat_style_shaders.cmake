# Build helper, called by CMakeLists.txt: concatenates the generated Diffuser style shader headers in DIR into OUT.
file(READ ${DIR}/gs_down.h A)
file(READ ${DIR}/gs_warp.h B)
file(READ ${DIR}/gs_apply.h C)
file(WRITE ${OUT} "#pragma once\n${A}\n${B}\n${C}\n")
