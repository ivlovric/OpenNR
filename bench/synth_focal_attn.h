#pragma once
// Synthetic focal attention elements for the standard OpenNR_Bench run (no model files).
#include "focal_plan.h"
#include <initializer_list>

struct FocalLayout {
    uint32_t S, SE;
    uint32_t qOff, kOff, vOff, qSc, kSc, vSc;
    uint64_t bytes;
};

static FocalLayout MakeFocalLayout(uint32_t S, uint32_t H, uint32_t P) {
    FocalLayout f{};
    f.S = S; f.SE = S + 2u * P;
    uint64_t off = 0;
    auto take = [&](uint64_t b) -> uint32_t {
        uint32_t r = (uint32_t)off;
        off += AlignUp(b, 256);
        return r;
    };
    f.qOff = take((uint64_t)S * H * 128);
    f.kOff = take((uint64_t)f.SE * H * 128);
    f.vOff = take((uint64_t)f.SE * H * 128);
    f.qSc  = take((uint64_t)S * H * 4);
    f.kSc  = take((uint64_t)f.SE * H * 4);
    f.vSc  = take((uint64_t)f.SE * H * 4);
    f.bytes = off;
    return f;
}

static Disp MakeDisp(ID3D12PipelineState* pso, std::initializer_list<uint32_t> c, UINT x, UINT y, UINT z = 1) {
    Disp d; d.pso = pso; d.x = x; d.y = y; d.z = z;
    size_t i = 0;
    for (uint32_t v : c) d.c[i++] = v;
    return d;
}

static std::vector<Disp> MakeFocalDispatches(Shaders& s, const FocalPlanData& fp, uint32_t gh, uint32_t gw,
                                             uint32_t outBuf, uint32_t cosOff, uint32_t sinOff) {
    const uint32_t H = kAttnH, T = 512, N = gh * gw, S = T + 2u * N;
    FocalLayout f = MakeFocalLayout(S, H, fp.P);
    std::vector<Disp> ds;
    ds.push_back(MakeDisp(s.focalQuant.Get(), { S, H, f.SE, f.qOff, f.kOff, f.vOff, f.qSc, f.kSc, f.vSc }, S, H, 3));
    if (fp.P > 0)
        ds.push_back(MakeDisp(s.focalPool.Get(), { S, H, f.SE, fp.P, T, N, f.kOff, f.vOff, f.kSc, f.vSc,
            cosOff, sinOff, fp.off.poolDescOff, fp.off.poolSrcOff, fp.off.poolRopeCosOff, fp.off.poolRopeSinOff },
            2u * fp.P, H, 1));
    ds.push_back(MakeDisp(s.focalAttn.Get(), { S, H, f.SE, fp.nTiles, f.qOff, f.kOff, f.vOff, outBuf,
        0, f.qSc, f.kSc, f.vSc, fp.off.tileDescOff, fp.off.qIdxOff, fp.off.kIdxOff }, fp.nTiles, H, 1));
    return ds;
}

static bool EnsureFocalShaders(Gpu& g, Shaders& s) {
    if (s.focalTried) return s.focalAttn && s.focalQuant && s.focalPool;
    s.focalTried = true;
    if (!s.sm610) { s.focalReason = "INT8 focal attention needs SM 6.10 LinAlg"; return false; }
    if (!g.rsFocal) {
        s.focalReason = "focal root signature unavailable";
        return false;
    }
    auto* rs = g.rsFocal.Get();
    s.focalQuant = LoadPso(g, rs, Cso(s, "cso", "quant_qkv_focal.cso"), nullptr, &s.focalReason);
    s.focalPool = LoadPso(g, rs, Cso(s, "cso", "focal_pool_kv.cso"), nullptr, &s.focalReason);
    if (!s.focalQuant || !s.focalPool) return false;

    // Same focal selection as the plugin: NVIDIA focal requires I8 16x32x16; Intel focal requires I8 8x32x16.
    const char* primary = nullptr;
    std::string gateNote;
    if (!s.forcePortableFocal) {
        if (s.vendor == 0x8086) primary = "flash_attn_focal_i8.cso";
        else if (s.vendor == 0x10DE) primary = "flash_attn_focal_i8_nvidia.cso";
    }
    if (primary && s.vendor == 0x10DE && s.caps.probed && !s.caps.i8_16x32x16) {
        gateNote = std::string("plugin uses spec-portable focal shader because NVIDIA focal attention requires I8 16x32x16");
        primary = nullptr;
    } else if (primary && s.vendor != 0x10DE && s.plan.preferPortableI8) {
        gateNote = std::string("plugin uses spec-portable focal shader because its focal selection requires I8 8x32x16 for ") + primary;
        primary = nullptr;
    } else if (primary) {
        const std::string missing = BenchMissingShape(s, primary);
        if (!missing.empty()) {
            gateNote = std::string(primary) + " skipped: needs " + missing;
            primary = nullptr;
        }
    }
    std::string primaryErr;
    if (primary) {
        s.focalName = primary;
        s.focalAttn = LoadPso(g, rs, Cso(s, "cso", primary), nullptr, &primaryErr);
    }
    if (!s.focalAttn) {
        s.focalName = "flash_attn_focal_i8_portable.cso";
        s.focalAttn = LoadPso(g, rs, Cso(s, "cso", s.focalName), nullptr, &s.focalReason);
        if (s.focalAttn && primary) s.focalReason = "vendor focal PSO failed; ran spec-portable focal shader";
        if (s.focalAttn && !gateNote.empty()) s.focalReason = gateNote;
    }
    return s.focalAttn != nullptr;
}

static void BindFocal(Gpu& g, Buf& W0, Buf& W1, Buf& WA, Buf& FP, Buf& B0, Buf& B1, Buf& B2, Buf& B3, Buf& B4) {
    BindDiff(g, W0, W1, WA, B0, B1, B2, B3, B4);
    D3D12_SHADER_RESOURCE_VIEW_DESC d{};
    d.Format = DXGI_FORMAT_R32_TYPELESS; d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Buffer.NumElements = (UINT)(FP.bytes / 4); d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    auto h = g.heapDiff->GetCPUDescriptorHandleForHeapStart();
    h.ptr += (SIZE_T)8 * g.inc;
    g.dev->CreateShaderResourceView(FP.res.Get(), &d, h);
}

static void BindFocalTimeline(Gpu& g, Buf& W0, Buf& W1, Buf& WA, Buf& FP, Buf& B0, Buf& B1, Buf& B2, Buf& B3, Buf& B4) {
    // Duplicate the main descriptor table at slot 9 so only focal passes see a different RoPE buffer.
    auto cpu0 = g.heapDiff->GetCPUDescriptorHandleForHeapStart();
    D3D12_SHADER_RESOURCE_VIEW_DESC d{};
    d.Format = DXGI_FORMAT_R32_TYPELESS; d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    Buf* srvs[3] = { &W0, &W1, &WA };
    for (UINT i = 0; i < 3; i++) {
        d.Buffer.NumElements = (UINT)(srvs[i]->bytes / 4);
        auto h = cpu0; h.ptr += (SIZE_T)(9 + i) * g.inc;
        g.dev->CreateShaderResourceView(srvs[i]->res.Get(), &d, h);
    }
    D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
    u.Format = DXGI_FORMAT_R32_TYPELESS; u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    Buf* uavs[5] = { &B0, &B1, &B2, &B3, &B4 };
    for (UINT i = 0; i < 5; i++) {
        u.Buffer.NumElements = (UINT)(uavs[i]->bytes / 4);
        auto h = cpu0; h.ptr += (SIZE_T)(12 + i) * g.inc;
        g.dev->CreateUnorderedAccessView(uavs[i]->res.Get(), nullptr, &u, h);
    }
    d.Buffer.NumElements = (UINT)(FP.bytes / 4);
    auto h = cpu0; h.ptr += (SIZE_T)8 * g.inc;
    g.dev->CreateShaderResourceView(FP.res.Get(), &d, h);
}

static void SynthRope(std::vector<float>& rope, uint32_t gh, uint32_t gw) {
    const uint32_t T = 512, N = gh * gw, S = T + 2u * N;
    rope.assign((size_t)S * 128u * 2u, 0.0f);
    float* c = rope.data();
    float* sn = rope.data() + (size_t)S * 128u;
    const size_t count = (size_t)S * 128u;
    for (size_t i = 0; i < count; i++) c[i] = 1.0f;
    double freq[16];
    for (int i = 0; i < 16; i++) freq[i] = 1.0 / std::pow(2000.0, (2.0 * i) / 32.0);
    for (uint32_t stream = 0; stream < 2; stream++) {
        for (uint32_t p = 0; p < N; p++) {
            size_t tok = T + (size_t)stream * N + p;
            double coords[4] = { stream ? 10.0 : 0.0, (double)(p / gw), (double)(p % gw), 0.0 };
            for (int a = 0; a < 4; a++) for (int i = 0; i < 16; i++) {
                double ang = coords[a] * freq[i];
                float cv = (float)std::cos(ang), sv = (float)std::sin(ang);
                size_t d = tok * 128u + a * 32u + i * 2u;
                c[d] = c[d + 1] = cv;
                sn[d] = sn[d + 1] = sv;
            }
        }
    }
}

// Independent CPU formulation of focal attention: derive levels and pooled cells from the window definition.
static void RefFocalAttention(const std::vector<uint16_t>& Q, const std::vector<uint16_t>& K,
                              const std::vector<uint16_t>& V, const std::vector<float>& rope,
                              uint32_t gh, uint32_t gw, const std::vector<uint32_t>& queries,
                              const std::vector<uint32_t>& heads, std::vector<float>& ref) {
    const uint32_t H = kAttnH, D = 128, T = 512, N = gh * gw, S = T + 2u * N;
    const float* rc = rope.data();
    const float* rs = rope.data() + (size_t)S * D;
    ref.clear();
    for (uint32_t q : queries) {
        for (uint32_t h : heads) {
            std::vector<float> keys, vals;
            auto addToken = [&](uint32_t t) {
                size_t at = ((size_t)t * H + h) * D;
                for (uint32_t d = 0; d < D; d++) keys.push_back(F16ToF32(K[at + d]));
                for (uint32_t d = 0; d < D; d++) vals.push_back(F16ToF32(V[at + d]));
            };
            if (q < T) {
                for (uint32_t t = 0; t < S; t++) addToken(t);
            } else {
                uint32_t p = (q - T) % N;
                uint32_t y0 = (p / gw / 8u) * 8u, x0 = (p % gw / 8u) * 8u;
                uint32_t y1 = std::min(gh, y0 + 8u), x1 = std::min(gw, x0 + 8u);
                std::vector<uint32_t> level(N, 3u);
                std::vector<std::vector<uint32_t>> coarse;
                for (int li = 0; li < 3; li++) {
                    uint32_t wh = 24u << li, ww = wh;
                    int hy = (int)std::nearbyint(0.5 * (y0 + y1) - 0.5 * wh);
                    int hx = (int)std::nearbyint(0.5 * (x0 + x1) - 0.5 * ww);
                    hy = std::max(0, std::min(hy, (int)gh - (int)wh));
                    hx = std::max(0, std::min(hx, (int)gw - (int)ww));
                    for (uint32_t y = (uint32_t)hy; y < std::min(gh, (uint32_t)hy + wh); y++)
                        for (uint32_t x = (uint32_t)hx; x < std::min(gw, (uint32_t)hx + ww); x++)
                            level[y * gw + x] = std::min(level[y * gw + x], (uint32_t)li);
                }
                for (uint32_t li = 1; li <= 3; li++) {
                    uint32_t f = 1u << li;
                    std::map<uint32_t, std::vector<uint32_t>> cells;
                    for (uint32_t i = 0; i < N; i++)
                        if (level[i] == li) cells[(i / gw / f) * gw + (i % gw) / f].push_back(i);
                    for (auto& kv : cells) coarse.push_back(std::move(kv.second));
                }
                for (uint32_t t = 0; t < T; t++) addToken(t);
                for (uint32_t stream = 0; stream < 2; stream++)
                    for (uint32_t i = 0; i < N; i++)
                        if (level[i] == 0) addToken(T + stream * N + i);
                for (uint32_t stream = 0; stream < 2; stream++) {
                    for (const auto& cell : coarse) {
                        double k[128] = {}, v[128] = {}, cy = 0, cx = 0;
                        for (uint32_t i : cell) {
                            size_t t = T + (size_t)stream * N + i;
                            size_t at = (t * H + h) * D;
                            cy += i / gw; cx += i % gw;
                            for (uint32_t d = 0; d < D; d += 2) {
                                double a = F16ToF32(K[at + d]), b = F16ToF32(K[at + d + 1]);
                                k[d] += a * rc[t * D + d] + b * rs[t * D + d];
                                k[d + 1] += b * rc[t * D + d + 1] - a * rs[t * D + d + 1];
                                v[d] += F16ToF32(V[at + d]);
                                v[d + 1] += F16ToF32(V[at + d + 1]);
                            }
                        }
                        cy /= cell.size(); cx /= cell.size();
                        float cc[128], ss[128];
                        focal_detail::Flux2Rope(stream ? 10.0 : 0.0, cy, cx, 0.0, cc, ss);
                        for (uint32_t d = 0; d < D; d += 2) {
                            double a = k[d] / cell.size(), b = k[d + 1] / cell.size();
                            keys.push_back((float)(a * cc[d] - b * ss[d]));
                            keys.push_back((float)(b * cc[d + 1] + a * ss[d + 1]));
                        }
                        for (uint32_t d = 0; d < D; d++) vals.push_back((float)(v[d] / cell.size()));
                    }
                }
            }
            size_t cnt = keys.size() / D;
            std::vector<double> sc(cnt);
            double mx = -1e300;
            size_t qa = ((size_t)q * H + h) * D;
            for (size_t t = 0; t < cnt; t++) {
                double z = 0;
                for (uint32_t d = 0; d < D; d++) z += (double)F16ToF32(Q[qa + d]) * keys[t * D + d];
                sc[t] = z / sqrt((double)D);
                mx = std::max(mx, sc[t]);
            }
            double sum = 0;
            for (double& z : sc) { z = exp(z - mx); sum += z; }
            std::vector<double> o(D, 0.0);
            for (size_t t = 0; t < cnt; t++)
                for (uint32_t d = 0; d < D; d++) o[d] += sc[t] * vals[t * D + d];
            for (uint32_t d = 0; d < D; d++) ref.push_back((float)(o[d] / sum));
        }
    }
}

static void RefFullHalf(const std::vector<uint16_t>& Q, const std::vector<uint16_t>& K,
                        const std::vector<uint16_t>& V, uint32_t S,
                        const std::vector<uint32_t>& queries, const std::vector<uint32_t>& heads,
                        std::vector<float>& ref) {
    const uint32_t H = kAttnH, D = 128;
    ref.clear();
    std::vector<float> k((size_t)S * D), v((size_t)S * D);
    for (uint32_t h : heads) {
        for (uint32_t t = 0; t < S; t++) for (uint32_t d = 0; d < D; d++) {
            k[(size_t)t * D + d] = F16ToF32(K[((size_t)t * H + h) * D + d]);
            v[(size_t)t * D + d] = F16ToF32(V[((size_t)t * H + h) * D + d]);
        }
        for (uint32_t q : queries) {
            std::vector<double> sc(S);
            double mx = -1e300;
            for (uint32_t t = 0; t < S; t++) {
                double z = 0;
                for (uint32_t d = 0; d < D; d++)
                    z += (double)F16ToF32(Q[((size_t)q * H + h) * D + d]) * k[(size_t)t * D + d];
                sc[t] = z / sqrt((double)D);
                mx = std::max(mx, sc[t]);
            }
            double sum = 0;
            for (double& z : sc) { z = exp(z - mx); sum += z; }
            std::vector<double> o(D, 0);
            for (uint32_t t = 0; t < S; t++)
                for (uint32_t d = 0; d < D; d++) o[d] += sc[t] * v[(size_t)t * D + d];
            for (uint32_t d = 0; d < D; d++) ref.push_back((float)(o[d] / sum));
        }
    }
    // Reorder from head-major to query-major.
    std::vector<float> ordered(ref.size());
    for (size_t qi = 0; qi < queries.size(); qi++)
        for (size_t hi = 0; hi < heads.size(); hi++)
            for (uint32_t d = 0; d < D; d++)
                ordered[(qi * heads.size() + hi) * D + d] = ref[(hi * queries.size() + qi) * D + d];
    ref.swap(ordered);
}

static void RunAttentionComparison(Gpu& g, Shaders& s, const Peaks& pk, int warmup, int passes,
                                   const char* res, uint32_t gh, uint32_t gw, std::vector<ElementRow>& rows) {
    const uint32_t H = kAttnH, D = kAttnD, T = 512, N = gh * gw, S = T + 2u * N;
    const size_t n = (size_t)S * H * D;
    char shape[96];
    snprintf(shape, sizeof(shape), "%s S%u H%u D%u", res, S, H, D);

    ElementRow ef, ec;
    for (ElementRow* e : { &ef, &ec }) {
        e->network = "Diffuser transformer"; e->shape = shape; e->priority = 10; e->mode = "SM 6.10";
    }
    ef.name = "flash_attn_int8"; ef.shader = s.attnI8Name;
    ec.name = "flash_attn_focal_int8";

    const bool focalOk = EnsureFocalShaders(g, s);
    ec.shader = s.focalName;
    bool fullOk = s.sm610 && s.attnI8 && s.quantQkv;
    if (!s.sm610) {
        ef.mode = "fallback"; ef.shader = s.attnF16Name; ef.status = "skipped";
        ef.reason = "INT8 flash attention needs SM 6.10 LinAlg; FP16 fallback is reported as flash_attn_fp16";
        ec.mode = "fallback"; ec.status = "skipped";
        ec.reason = "INT8 focal attention needs SM 6.10 LinAlg";
    } else {
        if (!fullOk) {
            ef.status = "skipped";
            ef.reason = "SM 6.10 INT8 flash attention PSO failed: " + (s.attnI8FbReason.empty() ? std::string("shader missing") : s.attnI8FbReason);
        }
        if (!focalOk) { ec.status = "error"; ec.reason = "focal attention PSO failed: " + s.focalReason; }
    }
    if (!fullOk && !focalOk) { rows.push_back(ef); rows.push_back(ec); return; }
    if (focalOk && !s.forcePortableFocal && (s.vendor == 0x8086 || s.vendor == 0x10DE) &&
        s.focalName == "flash_attn_focal_i8_portable.cso")
        ec.reason = s.focalReason.empty() ? std::string("vendor focal PSO failed; ran spec-portable focal shader") : s.focalReason;

    printf("[OpenNR_Bench] flash_attn_int8 + flash_attn_focal_int8 %s\n", shape);
    fflush(stdout);

    std::vector<uint16_t> Q(n), K(n), V(n);
    std::mt19937 rng(3200u + S);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto* arr : { &Q, &K, &V })
        for (auto& x : *arr) x = F32ToF16(dist(rng));

    // Text query, target-image query, reference-image query, and the last (edge) tile.
    const std::vector<uint32_t> queries = { 0u, T + (gh / 2u) * gw + gw / 2u, T + N, S - 1u };
    const std::vector<uint32_t> heads = { 0u, H - 1u };

    auto check = [&](ElementRow& e, Buf& output, const std::vector<float>& ref) {
        std::vector<uint8_t> out;
        if (!Readback(g, output, n * 2, out)) { e.status = "error"; e.reason = "readback failed"; return; }
        std::vector<float> got;
        for (uint32_t q : queries) for (uint32_t h : heads) for (uint32_t d = 0; d < D; d++)
            got.push_back(LdHalf(out, (((size_t)q * H + h) * D + d) * 2));
        Compare(ref, got, e.maxAbsDiff, e.psnrDb, e.pass, 0.08, 0.02);
    };
    auto fail = [&](ElementRow& e, const char* why) { e.status = "error"; e.reason = why; };

    if (fullOk) {
        uint32_t qkvI8 = (uint32_t)AlignUp(n, 256);
        uint32_t sPad = (S + 31u) & ~31u;
        uint32_t vI8 = s.colV ? (uint32_t)AlignUp((uint64_t)sPad * H * 128, 256) : qkvI8;
        uint32_t scSz = (uint32_t)AlignUp((uint64_t)S * H * 4, 256);
        uint32_t qOff = 0, kOff = qOff + qkvI8, vOff = kOff + qkvI8;
        uint32_t qSc = vOff + vI8, kSc = qSc + scSz, vSc = kSc + scSz;
        Buf W0, W1, WA, B0, B1, B2, B3, B4;
        if (!MakeSrvBuf(g, W0, 256) || !MakeSrvBuf(g, W1, 256) || !MakeSrvBuf(g, WA, 256) ||
            !MakeUav(g, B0, (uint64_t)vSc + scSz) || !MakeUav(g, B1, n * 2) ||
            !MakeUav(g, B2, n * 2) || !MakeUav(g, B3, n * 2) || !MakeUav(g, B4, n * 2)) {
            fail(ef, "buffer allocation failed");
        } else if (!Upload(g, B2, Q.data(), n * 2) || !Upload(g, B3, K.data(), n * 2) || !Upload(g, B4, V.data(), n * 2)) {
            fail(ef, "buffer upload failed");
        } else {
            BindDiff(g, W0, W1, WA, B0, B1, B2, B3, B4);
            Disp dq = MakeDisp(s.quantQkv.Get(), { S, H, qOff, kOff, vOff, qSc, kSc, vSc },
                               s.colV ? (S + 31u) / 32u : S, H, 3);
            Disp da = MakeDisp(s.attnI8.Get(), { S, H, qOff, kOff, vOff, 1, 0, qSc, kSc, vSc },
                               (S + s.attnI8BQ - 1) / s.attnI8BQ, H, 1);
            if (!TimeDispatches(g, false, { dq }, 0, 1, ef.medianMs)) fail(ef, "quant dispatch failed");
            else if (!TimeDispatches(g, false, { da }, warmup, passes, ef.medianMs)) fail(ef, "dispatch failed");
            else {
                ef.minMs = gLastMinMs;
                double ops = 4.0 * S * S * H * D;
                ef.metric = "TOPS";
                ef.achieved = ef.medianMs > 0 ? ops / (ef.medianMs * 1e-3) / 1e12 : 0;
                SetPct(ef, pk.int8Tops);
                std::vector<float> ref;
                RefFullHalf(Q, K, V, S, queries, heads, ref);
                check(ef, B1, ref);
            }
        }
    }
    rows.push_back(ef);
    PrintElemProgress(ef);

    if (focalOk) {
        FocalPlanData fp = BuildFocalPlan(gh, gw, T, 8u);
        FocalLayout f = MakeFocalLayout(S, H, fp.P);
        std::vector<float> rope;
        SynthRope(rope, gh, gw);
        Buf W0, W1, WA, FP, B0, B1, B2, B3, B4;
        if (!MakeSrvBuf(g, W0, 256) || !MakeSrvBuf(g, W1, 256) || !MakeSrvBuf(g, WA, rope.size() * 4) ||
            !MakeSrvBuf(g, FP, fp.blob.size()) || !MakeUav(g, B0, f.bytes) || !MakeUav(g, B1, n * 2) ||
            !MakeUav(g, B2, n * 2) || !MakeUav(g, B3, n * 2) || !MakeUav(g, B4, n * 2)) {
            fail(ec, "buffer allocation failed");
        } else if (!UploadSrv(g, WA, rope.data(), rope.size() * 4) || !UploadSrv(g, FP, fp.blob.data(), fp.blob.size()) ||
                   !Upload(g, B2, Q.data(), n * 2) || !Upload(g, B3, K.data(), n * 2) || !Upload(g, B4, V.data(), n * 2)) {
            fail(ec, "buffer upload failed");
        } else {
            BindFocal(g, W0, W1, WA, FP, B0, B1, B2, B3, B4);
            auto ds = MakeFocalDispatches(s, fp, gh, gw, 1, 0, S * D * 4u);
            Disp da = ds.back(); ds.pop_back();
            // Quantize and pool once, then time the attention kernel alone (same convention as flash_attn_int8).
            g.useFocalRs = true;
            bool ok = TimeDispatches(g, false, ds, 0, 1, ec.medianMs);
            if (!ok) fail(ec, "focal quant/pool dispatch failed");
            else if (!TimeDispatches(g, false, { da }, warmup, passes, ec.medianMs)) { ok = false; fail(ec, "dispatch failed"); }
            else { ec.minMs = gLastMinMs; }
            g.useFocalRs = false;
            if (ok) {
                double pairs = 0;
                for (uint32_t t = 0; t < fp.nTiles; t++) {
                    uint32_t td[4];
                    memcpy(td, fp.blob.data() + fp.off.tileDescOff + t * 16u, sizeof(td));
                    pairs += (double)td[1] * td[3];
                }
                ec.metric = "TOPS";
                ec.achieved = ec.medianMs > 0 ? 4.0 * pairs * H * D / (ec.medianMs * 1e-3) / 1e12 : 0;
                SetPct(ec, pk.int8Tops);
                std::vector<float> ref;
                RefFocalAttention(Q, K, V, rope, gh, gw, queries, heads, ref);
                check(ec, B1, ref);
            }
        }
    }
    rows.push_back(ec);
    PrintElemProgress(ec);
}
