file(READ ${DIR}/gs_down.h A)
file(READ ${DIR}/gs_warp.h B)
file(READ ${DIR}/gs_apply.h C)
file(WRITE ${OUT} "#pragma once\n${A}\n${B}\n${C}\n")
