#include <cstdio>
#include <string>
#include "../bench/bench_report.h"
using namespace opennr_bench;

static BenchReport Make(size_t n, bool longNames) {
    BenchReport r;
    r.gpuName = longNames ? std::string(80, 'G') : "Intel(R) Arc(TM) B580 Graphics";
    r.vendorId = 0x8086; r.deviceId = 0xE20B; r.vramMb = 12288;
    r.driverVersion = "32.0.101.9263"; r.osBuild = "10.0.26100";
    r.highestSm = 0x6A; r.linalgTier = 1;
    r.vendorVariant = "Intel";
    for (size_t i = 0; i < n; i++) {
        ElementRow e;
        e.network = "Diffuser transformer";
        e.name = (longNames ? "very_long_element_name_" : "elem_") + std::to_string(i);
        e.medianMs = 1.23 + i;
        e.achieved = 100.5;
        e.metric = "TOPS";
        e.psnrDb = 55.5;
        e.pass = true;
        e.status = "ok";
        e.mode = "SM 6.10";
        e.priority = (int)(n - i);
        r.elements.push_back(e);
    }
    return r;
}

int main() {
    int fails = 0;
    {
        auto r = Make(39, false);
        bool tr = false;
        auto url = BuildIssueUrl(r, kDefaultBenchRepo, &tr);
        printf("normal_url len=%zu trunc=%d\n", url.size(), tr ? 1 : 0);
        if (url.size() > kMaxIssueUrlLen || tr) fails++;
        if (url.find("labels=bench-report") == std::string::npos) fails++;
    }
    {
        auto r = Make(39, false);
        auto url = BuildIssueUrl(r, "someone/other");
        printf("repo_override len=%zu\n", url.size());
        if (url.find("github.com/someone/other/issues/new") == std::string::npos) fails++;
    }
    {
        auto r = Make(400, true);
        bool tr = false;
        auto url = BuildIssueUrl(r, kDefaultBenchRepo, &tr);
        printf("worst_case_url len=%zu trunc=%d\n", url.size(), tr ? 1 : 0);
        if (url.size() > kMaxIssueUrlLen || !tr) fails++;
        if (url.find("truncated") == std::string::npos) fails++;
    }
    {
        auto r = Make(2, false);
        r.linalgWaveShapes.push_back("F16*F16->F16 M16 K16 N16 wave 32..32 flags=0x1");
        r.psoErrors.push_back("cso\\linear_w8a8_nvidia.cso: driver rejected PSO (CreateComputePipelineState hr=0x80070057)");
        ElementRow sk;
        sk.network = "Diffuser transformer"; sk.name = "flash_attn_int8"; sk.mode = "fallback";
        sk.status = "skipped"; sk.reason = "needs SM 6.10"; sk.pass = false;
        r.elements.push_back(sk);
        auto txt = BuildReportTxt(r);
        auto js = BuildFullReportJson(r);
        if (txt.find("flash_attn_int8: 0.000 ms, 0.00 , SKIP") == std::string::npos) { printf("skip summary fail\n"); fails++; }
        if (txt.find("Correctness: 2 pass, 0 fail/error, 1 skipped") == std::string::npos) { printf("skip count fail\n"); fails++; }
        if (txt.find("PSO load warnings/errors (1):") == std::string::npos) { printf("psoErrors txt fail\n"); fails++; }
        if (txt.find("LinAlg native wave shapes (1):") == std::string::npos) { printf("waveShapes txt fail\n"); fails++; }
        if (js.find("\"correctness\": \"skip\"") == std::string::npos) { printf("skip json fail\n"); fails++; }
        if (js.find("\"pso_errors\":") == std::string::npos) { printf("pso_errors json fail\n"); fails++; }
    }
    printf(fails ? "BENCH_URL_FAIL %d\n" : "BENCH_URL_PASS\n", fails);
    return fails ? 1 : 0;
}
