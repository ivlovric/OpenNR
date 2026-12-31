#include <cstdio>
#include <cstdlib>
#include <cmath>
#include "../src/focal_plan.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: focal_plan_test <gh> <gw> [txt=512] [tile=8]\n");
        return 1;
    }
    uint32_t gh = (uint32_t)atoi(argv[1]);
    uint32_t gw = (uint32_t)atoi(argv[2]);
    uint32_t txt = (argc > 3) ? (uint32_t)atoi(argv[3]) : 512u;
    uint32_t tile = (argc > 4) ? (uint32_t)atoi(argv[4]) : 8u;

    FocalPlanData fp = BuildFocalPlan(gh, gw, txt, tile, nullptr);
    const uint32_t* poolDesc = (const uint32_t*)(fp.blob.data() + fp.off.poolDescOff);
    const uint32_t* poolSrc  = (const uint32_t*)(fp.blob.data() + fp.off.poolSrcOff);
    const float*    poolCos  = (const float*)   (fp.blob.data() + fp.off.poolRopeCosOff);
    const float*    poolSin  = (const float*)   (fp.blob.data() + fp.off.poolRopeSinOff);
    const uint32_t* tileDesc = (const uint32_t*)(fp.blob.data() + fp.off.tileDescOff);
    const uint32_t* qIdx     = (const uint32_t*)(fp.blob.data() + fp.off.qIdxOff);
    const uint32_t* kIdx     = (const uint32_t*)(fp.blob.data() + fp.off.kIdxOff);

    // Compute deterministic checksums + summary for exact Python comparison
    uint64_t hPoolSrc = 14695981039346656037ull;
    uint32_t sumCnt = 0;
    for (uint32_t p = 0; p < fp.P; p++) {
        uint32_t off = poolDesc[p * 2u], cnt = poolDesc[p * 2u + 1u];
        sumCnt += cnt;
        hPoolSrc = (hPoolSrc ^ cnt) * 1099511628211ull;
        for (uint32_t j = 0; j < cnt; j++) hPoolSrc = (hPoolSrc ^ poolSrc[off + j]) * 1099511628211ull;
    }

    uint64_t hQ = 14695981039346656037ull;
    uint64_t hK = 14695981039346656037ull;
    uint32_t totalQ = 0, totalK = 0;
    for (uint32_t t = 0; t < fp.nTiles; t++) {
        uint32_t qOff = tileDesc[t*4+0], qCnt = tileDesc[t*4+1];
        uint32_t kOff = tileDesc[t*4+2], kCnt = tileDesc[t*4+3];
        totalQ += qCnt;
        hQ = (hQ ^ qCnt) * 1099511628211ull;
        for (uint32_t i = 0; i < qCnt; i++) hQ = (hQ ^ qIdx[qOff + i]) * 1099511628211ull;
        hK = (hK ^ kCnt) * 1099511628211ull;
        if (kOff != 0xFFFFFFFFu) {
            totalK += kCnt;
            for (uint32_t i = 0; i < kCnt; i++) hK = (hK ^ kIdx[kOff + i]) * 1099511628211ull;
        }
    }

    double sumCos = 0.0, sumSin = 0.0;
    for (size_t i = 0; i < (size_t)2u * fp.P * 128u; i++) {
        sumCos += (double)poolCos[i];
        sumSin += (double)poolSin[i];
    }

    printf("P=%u nTiles=%u sumCnt=%u totalQ=%u totalK=%u hPool=%llu hQ=%llu hK=%llu sumCos=%.6f sumSin=%.6f blobBytes=%zu\n",
           fp.P, fp.nTiles, sumCnt, totalQ, totalK,
           (unsigned long long)hPoolSrc, (unsigned long long)hQ, (unsigned long long)hK,
           sumCos, sumSin, fp.blob.size());
    return 0;
}
