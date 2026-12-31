#include "exr_write.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace hairfinish {

namespace {

void put_i32(std::ostream& o, int32_t v) {
    o.write(reinterpret_cast<const char*>(&v), 4);
}

void put_u64(std::ostream& o, uint64_t v) {
    o.write(reinterpret_cast<const char*>(&v), 8);
}

void put_u8(std::ostream& o, uint8_t v) {
    o.write(reinterpret_cast<const char*>(&v), 1);
}

void put_f32(std::ostream& o, float v) {
    o.write(reinterpret_cast<const char*>(&v), 4);
}

void put_cstr(std::ostream& o, const char* s) {
    o.write(s, static_cast<std::streamsize>(std::strlen(s) + 1));
}

bool channel_less(const ExrChannel& a, const ExrChannel& b) {
    return std::strcmp(a.name, b.name) < 0;
}

} // namespace

bool write_float_exr(const char* path, int width, int height,
                     const std::vector<ExrChannel>& channels) {
    if (path == nullptr || width <= 0 || height <= 0 || channels.empty())
        return false;
    for (const auto& ch : channels) {
        if (ch.name == nullptr || ch.data == nullptr)
            return false;
    }

    // OpenEXR interleaved scanlines MUST follow alphabetical channel order.
    std::vector<ExrChannel> sorted = channels;
    std::sort(sorted.begin(), sorted.end(), channel_less);

    std::ofstream out(path, std::ios::binary);
    if (!out)
        return false;

    put_i32(out, 20000630);
    put_i32(out, 2); // OpenEXR v2, single-part scanline

    put_cstr(out, "channels");
    put_cstr(out, "chlist");
    int32_t chlist_size = 1;
    for (const auto& ch : sorted)
        chlist_size += static_cast<int32_t>(std::strlen(ch.name) + 1 + 16);
    put_i32(out, chlist_size);
    for (const auto& ch : sorted) {
        put_cstr(out, ch.name);
        put_i32(out, 2); // FLOAT
        put_u8(out, 0);
        put_u8(out, 0);
        put_u8(out, 0);
        put_u8(out, 0);
        put_i32(out, 1);
        put_i32(out, 1);
    }
    put_u8(out, 0);

    put_cstr(out, "compression");
    put_cstr(out, "compression");
    put_i32(out, 1);
    put_u8(out, 0); // NONE

    put_cstr(out, "dataWindow");
    put_cstr(out, "box2i");
    put_i32(out, 16);
    put_i32(out, 0);
    put_i32(out, 0);
    put_i32(out, width - 1);
    put_i32(out, height - 1);

    put_cstr(out, "displayWindow");
    put_cstr(out, "box2i");
    put_i32(out, 16);
    put_i32(out, 0);
    put_i32(out, 0);
    put_i32(out, width - 1);
    put_i32(out, height - 1);

    put_cstr(out, "lineOrder");
    put_cstr(out, "lineOrder");
    put_i32(out, 1);
    put_u8(out, 0); // INCREASING_Y

    put_cstr(out, "pixelAspectRatio");
    put_cstr(out, "float");
    put_i32(out, 4);
    put_f32(out, 1.0f);

    put_cstr(out, "screenWindowCenter");
    put_cstr(out, "v2f");
    put_i32(out, 8);
    put_f32(out, 0.0f);
    put_f32(out, 0.0f);

    put_cstr(out, "screenWindowWidth");
    put_cstr(out, "float");
    put_i32(out, 4);
    put_f32(out, 1.0f);

    put_u8(out, 0); // end header

    const int nscan = height;
    const int nch = static_cast<int>(sorted.size());
    const int32_t scan_payload = width * nch * 4;
    const int32_t scan_block = 8 + scan_payload;
    const uint64_t offset_table_pos = static_cast<uint64_t>(out.tellp());
    const uint64_t first_scan =
        offset_table_pos + static_cast<uint64_t>(nscan) * 8ull;

    for (int y = 0; y < nscan; ++y) {
        put_u64(out, first_scan + static_cast<uint64_t>(y) * static_cast<uint64_t>(scan_block));
    }

    const std::streamsize row_bytes = static_cast<std::streamsize>(width) * 4;
    for (int y = 0; y < nscan; ++y) {
        put_i32(out, y);
        put_i32(out, scan_payload);
        for (const auto& ch : sorted) {
            const float* src = ch.data + static_cast<size_t>(y) * static_cast<size_t>(width);
            out.write(reinterpret_cast<const char*>(src), row_bytes);
        }
    }
    return out.good();
}

bool write_game_frame_exr(const char* path, int width, int height,
                          const float* rgb_hwc,
                          const float* depth_hw,
                          const float* mask_hw,
                          const float* motion_xy) {
    if (path == nullptr || rgb_hwc == nullptr || width <= 0 || height <= 0)
        return false;

    const int n = width * height;
    std::vector<float> r(static_cast<size_t>(n));
    std::vector<float> g(static_cast<size_t>(n));
    std::vector<float> b(static_cast<size_t>(n));
    std::vector<float> z(static_cast<size_t>(n), 0.0f);
    std::vector<float> m(static_cast<size_t>(n), 0.0f);
    std::vector<float> mx(static_cast<size_t>(n), 0.0f);
    std::vector<float> my(static_cast<size_t>(n), 0.0f);

    for (int i = 0; i < n; ++i) {
        r[static_cast<size_t>(i)] = rgb_hwc[i * 3 + 0];
        g[static_cast<size_t>(i)] = rgb_hwc[i * 3 + 1];
        b[static_cast<size_t>(i)] = rgb_hwc[i * 3 + 2];
        if (depth_hw != nullptr)
            z[static_cast<size_t>(i)] = depth_hw[i];
        if (mask_hw != nullptr)
            m[static_cast<size_t>(i)] = mask_hw[i];
        if (motion_xy != nullptr) {
            mx[static_cast<size_t>(i)] = motion_xy[i * 2 + 0];
            my[static_cast<size_t>(i)] = motion_xy[i * 2 + 1];
        }
    }

    const std::vector<ExrChannel> chs = {
        {"Combined.R", r.data()},
        {"Combined.G", g.data()},
        {"Combined.B", b.data()},
        {"Z", z.data()},
        {"IndexOB.X", m.data()},
        {"Motion.X", mx.data()},
        {"Motion.Y", my.data()},
    };
    return write_float_exr(path, width, height, chs);
}

} // namespace hairfinish

// ---------------------------------------------------------------------------------------------
// HALF/FLOAT + ZIP writer (burst mode)
#include "miniz.h"
#include <cstdio>

namespace hairfinish {
namespace {

uint16_t f32_to_f16(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007FFFFFu;
    const int32_t exp = int32_t((x >> 23) & 0xFFu);
    if (exp == 255) return uint16_t(sign | 0x7C00u | (mant ? 0x200u : 0u)); // inf / nan
    int32_t e = exp - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7C00u);                           // overflow -> inf
    if (e <= 0) {                                                            // subnormal / zero
        if (e < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        const int shift = 14 - e;
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = (uint32_t(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;                  // round to nearest even
    return uint16_t(sign | h);
}

void app(std::vector<uint8_t>& o, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p); o.insert(o.end(), b, b + n);
}
void app_i32(std::vector<uint8_t>& o, int32_t v) { app(o, &v, 4); }
void app_u64(std::vector<uint8_t>& o, uint64_t v) { app(o, &v, 8); }
void app_u8(std::vector<uint8_t>& o, uint8_t v) { o.push_back(v); }
void app_f32(std::vector<uint8_t>& o, float v) { app(o, &v, 4); }
void app_str(std::vector<uint8_t>& o, const char* s) { app(o, s, std::strlen(s) + 1); }

} // namespace

bool write_exr(const char* path, int width, int height,
               const std::vector<ExrChannelT>& channels, bool zip, int zip_level) {
    if (!path || width <= 0 || height <= 0 || channels.empty()) return false;
    for (const auto& c : channels) if (!c.name || !c.data) return false;
    std::vector<ExrChannelT> ch = channels;
    std::sort(ch.begin(), ch.end(), [](const ExrChannelT& a, const ExrChannelT& b) { return std::strcmp(a.name, b.name) < 0; });

    std::vector<uint8_t> hdr;
    app_i32(hdr, 20000630); app_i32(hdr, 2);
    app_str(hdr, "channels"); app_str(hdr, "chlist");
    int32_t cl = 1; for (const auto& c : ch) cl += int32_t(std::strlen(c.name) + 1 + 16);
    app_i32(hdr, cl);
    for (const auto& c : ch) { app_str(hdr, c.name); app_i32(hdr, int32_t(c.type)); app_u8(hdr, 0); app_u8(hdr, 0); app_u8(hdr, 0); app_u8(hdr, 0); app_i32(hdr, 1); app_i32(hdr, 1); }
    app_u8(hdr, 0);
    app_str(hdr, "compression"); app_str(hdr, "compression"); app_i32(hdr, 1); app_u8(hdr, zip ? 3 : 0); // 3 = ZIP (16 lines)
    for (const char* wn : {"dataWindow", "displayWindow"}) {
        app_str(hdr, wn); app_str(hdr, "box2i"); app_i32(hdr, 16);
        app_i32(hdr, 0); app_i32(hdr, 0); app_i32(hdr, width - 1); app_i32(hdr, height - 1);
    }
    app_str(hdr, "lineOrder"); app_str(hdr, "lineOrder"); app_i32(hdr, 1); app_u8(hdr, 0);
    app_str(hdr, "pixelAspectRatio"); app_str(hdr, "float"); app_i32(hdr, 4); app_f32(hdr, 1.0f);
    app_str(hdr, "screenWindowCenter"); app_str(hdr, "v2f"); app_i32(hdr, 8); app_f32(hdr, 0.0f); app_f32(hdr, 0.0f);
    app_str(hdr, "screenWindowWidth"); app_str(hdr, "float"); app_i32(hdr, 4); app_f32(hdr, 1.0f);
    app_u8(hdr, 0);

    const int lines_per_block = zip ? 16 : 1;
    const int nblocks = (height + lines_per_block - 1) / lines_per_block;
    size_t px_bytes = 0; for (const auto& c : ch) px_bytes += (c.type == ExrPixel::Half ? 2 : 4);

    std::vector<std::vector<uint8_t>> blocks(static_cast<size_t>(nblocks));
    std::vector<uint8_t> raw, tmp;
    for (int bi = 0; bi < nblocks; ++bi) {
        const int y0 = bi * lines_per_block, y1 = std::min(height, y0 + lines_per_block);
        raw.clear(); raw.reserve(size_t(y1 - y0) * width * px_bytes);
        for (int y = y0; y < y1; ++y) {
            for (const auto& c : ch) {
                const float* row = c.data + size_t(y) * size_t(width);
                if (c.type == ExrPixel::Half) {
                    for (int x = 0; x < width; ++x) { const uint16_t h = f32_to_f16(row[x]); app(raw, &h, 2); }
                } else {
                    app(raw, row, size_t(width) * 4);
                }
            }
        }
        std::vector<uint8_t>& out = blocks[size_t(bi)];
        app_i32(out, y0);
        bool stored = false;
        if (zip) {
            // OpenEXR ZIP pre-processing: split even/odd bytes, then delta predictor.
            const size_t n = raw.size();
            tmp.resize(n);
            size_t i1 = 0, i2 = (n + 1) / 2;
            for (size_t i = 0; i < n; ++i) tmp[(i & 1) ? i2++ : i1++] = raw[i];
            int p = tmp[0];
            for (size_t i = 1; i < n; ++i) { const int d = int(tmp[i]) - p + (128 + 256); p = tmp[i]; tmp[i] = uint8_t(d); }
            mz_ulong clen = mz_compressBound(mz_ulong(n));
            std::vector<uint8_t> cbuf(static_cast<size_t>(clen));
            if (mz_compress2(cbuf.data(), &clen, tmp.data(), mz_ulong(n), std::clamp(zip_level, 1, 9)) == MZ_OK && size_t(clen) < n) {
                app_i32(out, int32_t(clen)); app(out, cbuf.data(), size_t(clen)); stored = true;
            }
        }
        if (!stored) { app_i32(out, int32_t(raw.size())); app(out, raw.data(), raw.size()); }
    }

    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    bool ok = std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size();
    uint64_t off = uint64_t(hdr.size()) + uint64_t(nblocks) * 8ull;
    std::vector<uint8_t> table; table.reserve(size_t(nblocks) * 8);
    for (const auto& b : blocks) { app_u64(table, off); off += b.size(); }
    ok = ok && std::fwrite(table.data(), 1, table.size(), f) == table.size();
    for (const auto& b : blocks) ok = ok && std::fwrite(b.data(), 1, b.size(), f) == b.size();
    ok = (std::fclose(f) == 0) && ok;
    return ok;
}

} // namespace hairfinish
