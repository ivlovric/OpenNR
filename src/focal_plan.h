#pragma once
// Focal attention plan builder (CPU) matching window_attn.py::focal_plan() exactly.
// Produces a single contiguous GPU buffer (t3) with pool metadata, center RoPE tables,
// and query/key tile index tables for focal_pool_kv.hlsl and flash_attn_focal_i8.hlsl.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

struct FocalPlanOffsets {
    uint32_t poolDescOff    = 0;
    uint32_t poolSrcOff     = 0;
    uint32_t poolRopeCosOff = 0;
    uint32_t poolRopeSinOff = 0;
    uint32_t tileDescOff    = 0;
    uint32_t qIdxOff        = 0;
    uint32_t kIdxOff        = 0;
};

struct FocalPlanData {
    uint32_t P = 0;
    uint32_t nTiles = 0;
    FocalPlanOffsets off{};
    std::vector<uint8_t> blob;
};

namespace focal_detail {

inline std::vector<std::pair<uint32_t, uint32_t>> Partition1D(uint32_t n, uint32_t w) {
    std::vector<std::pair<uint32_t, uint32_t>> out;
    if (w == 0 || w >= n) { out.push_back({0u, n}); return out; }
    for (uint32_t s = 0; s < n; s += w) out.push_back({s, (std::min)(n, s + w)});
    return out;
}

inline void CenteredWindow(uint32_t th0, uint32_t th1, uint32_t tw0, uint32_t tw1,
                           uint32_t wh, uint32_t ww, uint32_t gh, uint32_t gw,
                           uint32_t& h0Out, uint32_t& h1Out, uint32_t& w0Out, uint32_t& w1Out) {
    double ch = 0.5 * (double)(th0 + th1);
    double cw = 0.5 * (double)(tw0 + tw1);
    // Match Python round() (round-half-to-even via nearbyint under default FE_TONEAREST)
    int h0 = (int)std::nearbyint(ch - 0.5 * (double)wh);
    int w0 = (int)std::nearbyint(cw - 0.5 * (double)ww);
    h0 = (std::max)(0, (std::min)(h0, (int)gh - (int)wh));
    w0 = (std::max)(0, (std::min)(w0, (int)gw - (int)ww));
    h0Out = (uint32_t)h0;
    w0Out = (uint32_t)w0;
    h1Out = (std::min)(gh, (uint32_t)(h0 + (int)wh));
    w1Out = (std::min)(gw, (uint32_t)(w0 + (int)ww));
}

inline void Flux2Rope(double t, double y, double x, double l, float* outCos, float* outSin) {
    constexpr double theta = 2000.0;
    const double coords[4] = { t, y, x, l };
    for (int a = 0; a < 4; a++) {
        for (int i = 0; i < 16; i++) {
            double freq = 1.0 / std::pow(theta, (2.0 * (double)i) / 32.0);
            double ang  = coords[a] * freq;
            float c = (float)std::cos(ang);
            float s = (float)std::sin(ang);
            int d = a * 32 + i * 2;
            outCos[d] = c; outCos[d + 1] = c;
            outSin[d] = s; outSin[d + 1] = s;
        }
    }
}

} // namespace focal_detail

inline FocalPlanData BuildFocalPlan(uint32_t gh, uint32_t gw, uint32_t txt = 512u,
                                    uint32_t tile = 8u,
                                    const uint32_t winsIn[3][2] = nullptr) {
    const uint32_t defWins[3][2] = { {24u, 24u}, {48u, 48u}, {96u, 96u} };
    const uint32_t (*wins)[2] = winsIn ? winsIn : defWins;

    const uint32_t N = gh * gw;
    const uint32_t S = txt + 2u * N;

    struct PoolEntry {
        std::vector<uint32_t> idx;
        double cy = 0.0, cx = 0.0;
    };
    using PoolKey = std::tuple<uint32_t, uint32_t, std::vector<uint32_t>>;
    std::map<PoolKey, uint32_t> poolLookup;
    std::vector<PoolEntry> pools;

    auto getPoolId = [&](uint32_t f, uint32_t cell, const std::vector<uint32_t>& idx) -> uint32_t {
        PoolKey k(f, cell, idx);
        auto it = poolLookup.find(k);
        if (it != poolLookup.end()) return it->second;
        uint32_t id = (uint32_t)pools.size();
        poolLookup.emplace(std::move(k), id);
        double sy = 0.0, sx = 0.0;
        for (uint32_t v : idx) { sy += (double)(v / gw); sx += (double)(v % gw); }
        double inv = idx.empty() ? 0.0 : (1.0 / (double)idx.size());
        pools.push_back(PoolEntry{ idx, sy * inv, sx * inv });
        return id;
    };

    struct RawBlock {
        std::vector<uint32_t> query;
        std::vector<uint32_t> fine;
        std::vector<uint32_t> coarse;
    };
    std::vector<RawBlock> rawBlocks;

    auto rowParts = focal_detail::Partition1D(gh, tile);
    auto colParts = focal_detail::Partition1D(gw, tile);
    std::vector<uint8_t> level(N);

    for (auto [th0, th1] : rowParts) {
        for (auto [tw0, tw1] : colParts) {
            std::fill(level.begin(), level.end(), 3u);
            for (int li = 2; li >= 0; li--) {
                uint32_t h0, h1, w0, w1;
                focal_detail::CenteredWindow(th0, th1, tw0, tw1, wins[li][0], wins[li][1], gh, gw, h0, h1, w0, w1);
                for (uint32_t y = h0; y < h1; y++) {
                    for (uint32_t x = w0; x < w1; x++) level[y * gw + x] = (uint8_t)li;
                }
            }

            RawBlock rb;
            rb.query.reserve((th1 - th0) * (tw1 - tw0));
            for (uint32_t y = th0; y < th1; y++)
                for (uint32_t x = tw0; x < tw1; x++)
                    rb.query.push_back(y * gw + x);

            for (uint32_t i = 0; i < N; i++)
                if (level[i] == 0u) rb.fine.push_back(i);

            const uint32_t factors[3] = { 2u, 4u, 8u };
            for (int ci = 0; ci < 3; ci++) {
                uint32_t li = (uint32_t)(ci + 1);
                uint32_t f  = factors[ci];
                uint32_t gwF = (gw + f - 1u) / f;
                // Group tokens at level li by cell id, preserving raster order within each cell
                std::map<uint32_t, std::vector<uint32_t>> cellGroups;
                for (uint32_t i = 0; i < N; i++) {
                    if (level[i] == li) {
                        uint32_t c = ((i / gw) / f) * gwF + ((i % gw) / f);
                        cellGroups[c].push_back(i);
                    }
                }
                for (const auto& kv : cellGroups) {
                    rb.coarse.push_back(getPoolId(f, kv.first, kv.second));
                }
            }
            rawBlocks.push_back(std::move(rb));
        }
    }

    const uint32_t P = (uint32_t)pools.size();

    // Build pool descriptor & src arrays
    std::vector<uint32_t> poolDesc; poolDesc.reserve(P * 2u);
    std::vector<uint32_t> poolSrc;
    for (const auto& pe : pools) {
        poolDesc.push_back((uint32_t)poolSrc.size());
        poolDesc.push_back((uint32_t)pe.idx.size());
        poolSrc.insert(poolSrc.end(), pe.idx.begin(), pe.idx.end());
    }

    // Build pooled RoPE tables [2 * P, 128]
    std::vector<float> poolCos((size_t)2u * P * 128u);
    std::vector<float> poolSin((size_t)2u * P * 128u);
    for (uint32_t p = 0; p < P; p++) {
        focal_detail::Flux2Rope(0.0,  pools[p].cy, pools[p].cx, 0.0, &poolCos[(size_t)p * 128u],         &poolSin[(size_t)p * 128u]);
        focal_detail::Flux2Rope(10.0, pools[p].cy, pools[p].cx, 0.0, &poolCos[(size_t)(P + p) * 128u],   &poolSin[(size_t)(P + p) * 128u]);
    }

    // Build query tiles (text tiles first, then image focal block tiles)
    std::vector<uint32_t> tileDesc; // 4 u32s per tile: qBaseIdx, qCnt, kBaseIdx, kCnt
    std::vector<uint32_t> qIdx; qIdx.reserve(S);
    std::vector<uint32_t> kIdx;

    // Text queries: 0..txt-1 attend to all 0..S-1 (contiguous, kBaseIdx = 0xFFFFFFFFu)
    for (uint32_t q0 = 0; q0 < txt; q0 += 64u) {
        uint32_t cnt = (std::min)(64u, txt - q0);
        uint32_t qOff = (uint32_t)qIdx.size();
        for (uint32_t i = 0; i < cnt; i++) qIdx.push_back(q0 + i);
        tileDesc.push_back(qOff);
        tileDesc.push_back(cnt);
        tileDesc.push_back(0xFFFFFFFFu);
        tileDesc.push_back(S);
    }

    // Image focal blocks: target + ref queries share the same key list
    for (const auto& rb : rawBlocks) {
        uint32_t kOff = (uint32_t)kIdx.size();
        for (uint32_t i = 0; i < txt; i++) kIdx.push_back(i);
        for (uint32_t v : rb.fine)   kIdx.push_back(v + txt);
        for (uint32_t v : rb.fine)   kIdx.push_back(v + txt + N);
        for (uint32_t c : rb.coarse) kIdx.push_back(c + S);
        for (uint32_t c : rb.coarse) kIdx.push_back(c + S + P);
        uint32_t kCnt = (uint32_t)kIdx.size() - kOff;

        std::vector<uint32_t> qi;
        qi.reserve(rb.query.size() * 2u);
        for (uint32_t v : rb.query) qi.push_back(v + txt);
        for (uint32_t v : rb.query) qi.push_back(v + txt + N);

        for (uint32_t off = 0; off < (uint32_t)qi.size(); off += 64u) {
            uint32_t cnt = (std::min)(64u, (uint32_t)qi.size() - off);
            uint32_t qOff = (uint32_t)qIdx.size();
            qIdx.insert(qIdx.end(), qi.begin() + off, qi.begin() + off + cnt);
            tileDesc.push_back(qOff);
            tileDesc.push_back(cnt);
            tileDesc.push_back(kOff);
            tileDesc.push_back(kCnt);
        }
    }

    FocalPlanData out;
    out.P = P;
    out.nTiles = (uint32_t)(tileDesc.size() / 4u);

    auto appendBytes = [&](const void* ptr, size_t nBytes) -> uint32_t {
        while (out.blob.size() & 15u) out.blob.push_back(0);
        uint32_t o = (uint32_t)out.blob.size();
        if (nBytes > 0) {
            out.blob.resize(o + nBytes);
            std::memcpy(out.blob.data() + o, ptr, nBytes);
        }
        return o;
    };

    out.off.poolDescOff    = appendBytes(poolDesc.data(), poolDesc.size() * sizeof(uint32_t));
    out.off.poolSrcOff     = appendBytes(poolSrc.data(),  poolSrc.size()  * sizeof(uint32_t));
    out.off.poolRopeCosOff = appendBytes(poolCos.data(),  poolCos.size()  * sizeof(float));
    out.off.poolRopeSinOff = appendBytes(poolSin.data(),  poolSin.size()  * sizeof(float));
    out.off.tileDescOff    = appendBytes(tileDesc.data(), tileDesc.size() * sizeof(uint32_t));
    out.off.qIdxOff        = appendBytes(qIdx.data(),     qIdx.size()     * sizeof(uint32_t));
    out.off.kIdxOff        = appendBytes(kIdx.data(),     kIdx.size()     * sizeof(uint32_t));
    if (out.blob.size() < 256) out.blob.resize(256, 0);
    while (out.blob.size() & 255u) out.blob.push_back(0);
    return out;
}
