# Build helper, called by CMakeLists.txt: concatenates the generated capture shader headers in DIR into OUT.
file(READ ${DIR}/cap_acc.h A)
file(READ ${DIR}/cap_sum.h B)
file(READ ${DIR}/cap_out.h C)
file(READ ${DIR}/cap_gb.h D)
file(WRITE ${OUT} "#pragma once\n${A}\n${B}\n${C}\n${D}\n")
