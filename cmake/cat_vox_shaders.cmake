# Build helper, called by CMakeLists.txt: concatenates the generated voxel probe shader headers listed in ENTRIES (comma-separated) from DIR into OUT.
string(REPLACE "," ";" ENTRIES "${ENTRIES}")
set(ALL "#pragma once\n")
foreach(e ${ENTRIES})
  file(READ ${DIR}/vp_${e}.h X)
  string(APPEND ALL "${X}\n")
endforeach()
file(WRITE ${OUT} "${ALL}")
