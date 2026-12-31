# Build helper, called by CMakeLists.txt: concatenates the generated OpenNR_dlssd shader headers in DIR into OUT.
file(READ ${DIR}/sh_dumpf.h A)
file(READ ${DIR}/sh_dumpu.h B)
file(READ ${DIR}/sh_dumpi.h C)
file(READ ${DIR}/sh_blit.h D)
file(WRITE ${OUT} "#pragma once\n${A}\n${B}\n${C}\n${D}\n")
