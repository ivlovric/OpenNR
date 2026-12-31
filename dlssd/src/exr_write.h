// Minimal OpenEXR writer: scanline, NO_COMPRESSION, FLOAT channels (1..4). Public-domain-style, our own code.
#pragma once
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace exrw {
static void put32(std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; i++) b.push_back(uint8_t(v >> (8 * i))); }
static void put64(std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; i++) b.push_back(uint8_t(v >> (8 * i))); }
static void putf(std::vector<uint8_t>& b, float f) { uint32_t u; memcpy(&u, &f, 4); put32(b, u); }
static void puts_(std::vector<uint8_t>& b, const char* s) { while (*s) b.push_back(uint8_t(*s++)); b.push_back(0); }
static void attr(std::vector<uint8_t>& b, const char* name, const char* type, uint32_t size) { puts_(b, name); puts_(b, type); put32(b, size); }

// rgba: w*h float4 (row-major, top row first). channels: 1 -> "Y"(from .r), 2 -> R,G, 3 -> R,G,B, 4 -> R,G,B,A
inline bool WriteFloat4(const wchar_t* path, const float* rgba, int w, int h, int channels) {
    if (channels < 1 || channels > 4 || w <= 0 || h <= 0) return false;
    // Channel names must be sorted alphabetically: A, B, G, R (or Y alone).
    std::vector<std::pair<const char*, int>> ch; // name, source component
    if (channels == 1) ch = { { "Y", 0 } };
    else if (channels == 2) ch = { { "G", 1 }, { "R", 0 } };
    else if (channels == 3) ch = { { "B", 2 }, { "G", 1 }, { "R", 0 } };
    else ch = { { "A", 3 }, { "B", 2 }, { "G", 1 }, { "R", 0 } };
    std::vector<uint8_t> hd;
    put32(hd, 20000630u); put32(hd, 2u);
    uint32_t chSize = 1;
    for (auto& c : ch) chSize += uint32_t(strlen(c.first) + 1 + 16);
    attr(hd, "channels", "chlist", chSize);
    for (auto& c : ch) { puts_(hd, c.first); put32(hd, 2 /*FLOAT*/); hd.push_back(0); hd.push_back(0); hd.push_back(0); hd.push_back(0); put32(hd, 1); put32(hd, 1); }
    hd.push_back(0);
    attr(hd, "compression", "compression", 1); hd.push_back(0);
    attr(hd, "dataWindow", "box2i", 16); put32(hd, 0); put32(hd, 0); put32(hd, uint32_t(w - 1)); put32(hd, uint32_t(h - 1));
    attr(hd, "displayWindow", "box2i", 16); put32(hd, 0); put32(hd, 0); put32(hd, uint32_t(w - 1)); put32(hd, uint32_t(h - 1));
    attr(hd, "lineOrder", "lineOrder", 1); hd.push_back(0);
    attr(hd, "pixelAspectRatio", "float", 4); putf(hd, 1.0f);
    attr(hd, "screenWindowCenter", "v2f", 8); putf(hd, 0.f); putf(hd, 0.f);
    attr(hd, "screenWindowWidth", "float", 4); putf(hd, 1.0f);
    hd.push_back(0);
    const uint64_t lineBytes = uint64_t(w) * ch.size() * 4;
    const uint64_t first = hd.size() + uint64_t(h) * 8;
    for (int y = 0; y < h; y++) put64(hd, first + uint64_t(y) * (8 + lineBytes));
    FILE* f = _wfopen(path, L"wb");
    if (!f) return false;
    bool ok = fwrite(hd.data(), 1, hd.size(), f) == hd.size();
    std::vector<float> line(size_t(w) * ch.size());
    for (int y = 0; y < h && ok; y++) {
        const float* row = rgba + size_t(y) * w * 4;
        for (size_t c = 0; c < ch.size(); c++)
            for (int x = 0; x < w; x++) line[c * w + x] = row[size_t(x) * 4 + ch[c].second];
        int32_t yy = y; uint32_t sz = uint32_t(lineBytes);
        ok = fwrite(&yy, 4, 1, f) == 1 && fwrite(&sz, 4, 1, f) == 1 && fwrite(line.data(), 4, line.size(), f) == line.size();
    }
    fclose(f);
    return ok;
}
} // namespace exrw
