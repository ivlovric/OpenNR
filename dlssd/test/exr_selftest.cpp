#include <cstdio>
#include <cwchar>
#include "exr_write.h"
int main(int argc, char** argv) {
    int w = 37, h = 21; std::vector<float> d(size_t(w) * h * 4);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { float* p = &d[size_t(y * w + x) * 4]; p[0] = float(x); p[1] = float(y); p[2] = x * y * 0.5f; p[3] = 1.5f; }
    int ok = 1;
    for (int c = 1; c <= 4; c++) { wchar_t n[64]; swprintf(n, 64, L"exr_selftest_%d.exr", c); int r = exrw::WriteFloat4(n, d.data(), w, h, c); printf("ch%d %d\n", c, r); ok &= r; }
    return ok ? 0 : 1;
}
