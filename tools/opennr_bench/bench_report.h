#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace opennr_bench {

constexpr const char* kDefaultBenchRepo = "ivlovric/opennr";
constexpr size_t kMaxIssueUrlLen = 6000;
constexpr const char* kPrivacyNotice =
    "Data collected: GPU/adapter IDs, driver version, Windows build, D3D12 feature capabilities, "
    "shader variant selection, and micro-benchmark timings/correctness only. No username, hostname, IP, file paths, or personal data.";

struct ElementRow {
    std::string network;
    std::string name;
    std::string shape;
    std::string shader;
    std::string mode;
    std::string status = "ok";
    std::string reason;
    double medianMs = 0.0;
    double minMs = -1.0;
    std::string metric;
    double achieved = 0.0;
    double pctPeak = -1.0;
    double maxAbsDiff = 0.0;
    double psnrDb = 0.0;
    bool pass = false;
    int priority = 0;
};

struct BenchReport {
    std::string toolVersion = "3.3.0";
    std::string gpuName;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t subSysId = 0;
    uint32_t revision = 0;
    uint64_t vramMb = 0;
    std::string driverVersion;
    std::string osBuild;
    uint32_t smHr = 0;
    uint32_t highestSm = 0;
    uint32_t linalgHr = 0;
    uint32_t linalgTier = 0;
    bool waveOps = false;
    uint32_t waveLaneMin = 0;
    uint32_t waveLaneMax = 0;
    uint32_t totalLaneCount = 0;
    uint32_t groupsharedLimitBytes = 32768;
    std::string groupsharedNote = "D3D12 default 32768 B";
    std::string vendorVariant;
    std::string selectedVariant;
    std::vector<std::string> linalgWaveShapes;
    std::vector<std::string> linalgShapeProbes;
    std::vector<std::string> psoErrors;
    int warmup = 2;
    int passes = 10;
    std::vector<ElementRow> elements;
    std::string focalShader;
    std::string focalNote;
};

inline std::string JsonEsc(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
                else o += (char)c;
        }
    }
    return o;
}
inline std::string Hex32(uint32_t v) { char b[16]; snprintf(b, sizeof(b), "0x%08X", v); return b; }
inline std::string Hex16(uint32_t v) { char b[16]; snprintf(b, sizeof(b), "0x%04X", v); return b; }
inline std::string Fmt1(double v) { char b[32]; snprintf(b, sizeof(b), "%.1f", v); return b; }
inline std::string Fmt2(double v) { char b[32]; snprintf(b, sizeof(b), "%.2f", v); return b; }
inline std::string Fmt3(double v) { char b[32]; snprintf(b, sizeof(b), "%.3f", v); return b; }
inline std::string Fmt4(double v) { char b[40]; snprintf(b, sizeof(b), "%.4g", v); return b; }

inline std::string UrlEncode(const std::string& s) {
    static const char* hex = "0123456789ABCDEF";
    std::string o;
    for (unsigned char c : s) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~') o += (char)c;
        else { o += '%'; o += hex[c >> 4]; o += hex[c & 15]; }
    }
    return o;
}

inline std::vector<std::string> NetworkOrder(const BenchReport& r) {
    std::vector<std::string> order;
    for (const auto& e : r.elements)
        if (std::find(order.begin(), order.end(), e.network) == order.end()) order.push_back(e.network);
    return order;
}

inline std::string BuildFullReportJson(const BenchReport& r) {
    std::ostringstream o;
    o << "{\n  \"tool\": \"OpenNR_Bench\",\n  \"tool_version\": \"" << JsonEsc(r.toolVersion) << "\",\n";
    o << "  \"scope\": \"per-element micro-benchmarks, synthetic data, CPU-reference checks\",\n";
    o << "  \"privacy\": \"" << JsonEsc(kPrivacyNotice) << "\",\n";
    o << "  \"system\": {\n";
    o << "    \"gpu\": \"" << JsonEsc(r.gpuName) << "\",\n";
    o << "    \"vendor_id\": \"" << Hex16(r.vendorId) << "\",\n";
    o << "    \"device_id\": \"" << Hex16(r.deviceId) << "\",\n";
    o << "    \"subsystem_id\": \"" << Hex32(r.subSysId) << "\",\n";
    o << "    \"revision\": " << r.revision << ",\n";
    o << "    \"vram_mb\": " << r.vramMb << ",\n";
    o << "    \"driver\": \"" << JsonEsc(r.driverVersion) << "\",\n";
    o << "    \"os_build\": \"" << JsonEsc(r.osBuild) << "\",\n";
    o << "    \"shader_model\": \"" << Hex16(r.highestSm) << "\",\n";
    o << "    \"shader_model_hr\": \"" << Hex32(r.smHr) << "\",\n";
    o << "    \"linalg_tier\": " << r.linalgTier << ",\n";
    o << "    \"linalg_hr\": \"" << Hex32(r.linalgHr) << "\",\n";
    o << "    \"wave_ops\": " << (r.waveOps ? "true" : "false") << ",\n";
    o << "    \"wave_lane_min\": " << r.waveLaneMin << ",\n";
    o << "    \"wave_lane_max\": " << r.waveLaneMax << ",\n";
    o << "    \"total_lane_count\": " << r.totalLaneCount << ",\n";
    o << "    \"groupshared_limit_bytes\": " << r.groupsharedLimitBytes << ",\n";
    o << "    \"vendor_variant\": \"" << JsonEsc(r.vendorVariant) << "\",\n";
    o << "    \"selected_variant\": \"" << JsonEsc(r.selectedVariant) << "\",\n";
    o << "    \"linalg_wave_shapes\": [";
    for (size_t i = 0; i < r.linalgWaveShapes.size(); i++) {
        if (i) o << ", ";
        o << "\"" << JsonEsc(r.linalgWaveShapes[i]) << "\"";
    }
    o << "],\n";
    o << "    \"linalg_shape_probes\": [";
    for (size_t i = 0; i < r.linalgShapeProbes.size(); i++) {
        if (i) o << ", ";
        o << "\"" << JsonEsc(r.linalgShapeProbes[i]) << "\"";
    }
    o << "],\n";
    o << "    \"pso_errors\": [";
    for (size_t i = 0; i < r.psoErrors.size(); i++) {
        if (i) o << ", ";
        o << "\"" << JsonEsc(r.psoErrors[i]) << "\"";
    }
    o << "]\n  },\n";
    o << "  \"timing\": { \"warmup\": " << r.warmup << ", \"passes\": " << r.passes << ", \"statistic\": \"median\" },\n";
    o << "  \"networks\": [\n";
    auto nets = NetworkOrder(r);
    for (size_t ni = 0; ni < nets.size(); ni++) {
        o << "    { \"network\": \"" << JsonEsc(nets[ni]) << "\", \"elements\": [\n";
        bool first = true;
        for (const auto& e : r.elements) {
            if (e.network != nets[ni]) continue;
            if (!first) o << ",\n";
            first = false;
            o << "      { \"name\": \"" << JsonEsc(e.name) << "\", \"shape\": \"" << JsonEsc(e.shape) << "\"";
            o << ", \"shader\": \"" << JsonEsc(e.shader) << "\", \"mode\": \"" << JsonEsc(e.mode) << "\"";
            o << ", \"status\": \"" << JsonEsc(e.status) << "\"";
            if (!e.reason.empty()) o << ", \"reason\": \"" << JsonEsc(e.reason) << "\"";
            o << ", \"median_ms\": " << Fmt3(e.medianMs);
            o << ", \"metric\": \"" << JsonEsc(e.metric) << "\", \"achieved\": " << Fmt2(e.achieved);
            if (e.pctPeak >= 0) o << ", \"pct_peak\": " << Fmt1(e.pctPeak); else o << ", \"pct_peak\": null";
            o << ", \"max_abs_diff\": " << Fmt4(e.maxAbsDiff);
            o << ", \"psnr_db\": " << Fmt2(e.psnrDb);
            const char* corr = (e.status == "skipped") ? "skip" : ((e.status == "ok" && e.pass) ? "pass" : "fail");
            o << ", \"correctness\": \"" << corr << "\" }";
        }
        o << "\n    ] }" << (ni + 1 < nets.size() ? "," : "") << "\n";
    }
    o << "  ]\n}\n";
    return o.str();
}

inline std::string BuildReportTxt(const BenchReport& r) {
    std::ostringstream o;
    o << "OpenNR_Bench " << r.toolVersion << " - per-element micro-benchmarks (synthetic data)\n";
    o << "GPU: " << r.gpuName << " (" << Hex16(r.vendorId) << ":" << Hex16(r.deviceId) << ", " << r.vramMb << " MB)\n";
    o << "Driver: " << r.driverVersion << " | Windows: " << r.osBuild << " | SM: " << Hex16(r.highestSm)
      << " | LinAlg tier: " << r.linalgTier << " | Wave: " << r.waveLaneMin << ".." << r.waveLaneMax << "\n";
    o << "Vendor variant: " << r.vendorVariant << " | Selected: " << r.selectedVariant << "\n";
    o << "Selected focal attention: " << (r.focalShader.empty() ? std::string("unavailable") : r.focalShader)
      << (r.focalNote.empty() ? "" : " (" + r.focalNote + ")") << "\n";
    if (!r.linalgWaveShapes.empty()) {
        o << "LinAlg native wave shapes (" << r.linalgWaveShapes.size() << "):";
        for (const auto& ws : r.linalgWaveShapes) o << "\n  " << ws;
        o << "\n";
    }
    if (!r.linalgShapeProbes.empty()) {
        o << "LinAlg shape probes:";
        for (const auto& sp : r.linalgShapeProbes) o << "\n  " << sp;
        o << "\n";
    }
    if (!r.psoErrors.empty()) {
        o << "PSO load warnings/errors (" << r.psoErrors.size() << "):";
        for (const auto& pe : r.psoErrors) o << "\n  " << pe;
        o << "\n";
    }
    o << "Timing: GPU clock ramp warm-up (~1.5 s sustained load), then per element at least " << r.warmup
      << " warmup passes and >= 150 ms of warm-up work, " << r.passes << " timed passes, median\n";
    for (const auto& net : NetworkOrder(r)) {
        o << "\n== " << net << " ==\n";
        char line[512];
        snprintf(line, sizeof(line), "%-28s %-26s %-10s %9s %9s %10s %-6s %8s %10s %8s %s\n",
                 "element", "shape", "mode", "median", "min", "achieved", "unit", "%peak", "maxdiff", "PSNR", "check");
        o << line;
        for (const auto& e : r.elements) {
            if (e.network != net) continue;
            std::string pct = e.pctPeak >= 0 ? Fmt1(e.pctPeak) : "-";
            const bool spread = e.minMs > 0 && e.medianMs > 1.20 * e.minMs && (e.medianMs - e.minMs) > 0.02;
            std::string chk = e.status == "skipped" ? "SKIP" : (e.status != "ok" ? e.status : (e.pass ? "pass" : "FAIL"));
            if (spread && e.status == "ok") chk += " *spread";
            snprintf(line, sizeof(line), "%-28s %-26s %-10s %9s %9s %10s %-6s %8s %10s %8s %s\n",
                     e.name.c_str(), e.shape.c_str(), e.mode.c_str(), Fmt3(e.medianMs).c_str(),
                     e.minMs >= 0 ? Fmt3(e.minMs).c_str() : "-",
                     Fmt2(e.achieved).c_str(), e.metric.c_str(), pct.c_str(), Fmt4(e.maxAbsDiff).c_str(),
                     Fmt2(e.psnrDb).c_str(), chk.c_str());
            o << line;
            if (!e.reason.empty()) o << "    " << e.reason << "\n";
        }
    }
    o << "\nSummary\n";
    int pass = 0, fail = 0, skip = 0;
    for (const auto& e : r.elements) {
        const char* tag = "FAIL";
        if (e.status == "skipped") { skip++; tag = "SKIP"; }
        else if (e.status == "ok" && e.pass) { pass++; tag = "pass"; }
        else { fail++; tag = "FAIL"; }
        o << "  " << e.network << " / " << e.name << ": " << Fmt3(e.medianMs) << " ms, "
          << Fmt2(e.achieved) << " " << e.metric << ", " << tag << "\n";
    }
    o << "Correctness: " << pass << " pass, " << fail << " fail/error";
    if (skip > 0) o << ", " << skip << " skipped";
    o << "\n";
    int flagged = 0;
    for (const auto& e : r.elements) {
        if (e.minMs > 0 && e.medianMs > 1.20 * e.minMs && (e.medianMs - e.minMs) > 0.02) {
            if (!flagged) o << "Timing spread warnings (median > 1.20 x min; measurement may be unstable):\n";
            flagged++;
            char l[300];
            snprintf(l, sizeof(l), "  %s / %s %s: median %.3f ms, min %.3f ms (%.2fx)\n",
                     e.network.c_str(), e.name.c_str(), e.shape.c_str(), e.medianMs, e.minMs, e.medianMs / e.minMs);
            o << l;
        }
    }
    if (!flagged) o << "Timing spread: no element has median > 1.20 x min.\n";
    return o.str();
}

inline std::string BuildCompactIssueJson(const BenchReport& r, const std::vector<char>& keep, bool truncated) {
    std::ostringstream o;
    o << "{\"gpu\":\"" << JsonEsc(r.gpuName) << "\",\"ids\":\"" << Hex16(r.vendorId) << ":" << Hex16(r.deviceId) << "\"";
    o << ",\"driver\":\"" << JsonEsc(r.driverVersion) << "\",\"os\":\"" << JsonEsc(r.osBuild) << "\"";
    o << ",\"sm\":\"" << Hex16(r.highestSm) << "\",\"linalg_tier\":" << r.linalgTier;
    o << ",\"variant\":\"" << JsonEsc(r.vendorVariant) << "\"";
    int pass = 0, total = 0;
    for (const auto& e : r.elements) { total++; if (e.status == "ok" && e.pass) pass++; }
    o << ",\"pass\":" << pass << ",\"total\":" << total;
    if (truncated) o << ",\"truncated\":true";
    o << ",\"elements\":[";
    bool first = true;
    for (size_t i = 0; i < r.elements.size(); i++) {
        if (i < keep.size() && !keep[i]) continue;
        const auto& e = r.elements[i];
        if (!first) o << ",";
        first = false;
        const char* ctag = (e.status == "skipped") ? "skip" : ((e.status == "ok" && e.pass) ? "pass" : "fail");
        o << "[\"" << JsonEsc(e.name) << "\"," << Fmt1(e.medianMs) << "," << Fmt1(e.achieved) << ",\"" << e.metric << "\","
          << Fmt1(e.psnrDb) << ",\"" << ctag << "\"";
        if (e.mode == "fallback") o << ",\"fallback\"";
        o << "]";
    }
    o << "]}";
    return o.str();
}

inline std::string BuildIssueUrl(const BenchReport& r, const std::string& repo = kDefaultBenchRepo, bool* outTruncated = nullptr) {
    const std::string useRepo = repo.empty() ? kDefaultBenchRepo : repo;
    std::string gpuShort = r.gpuName.size() > 64 ? r.gpuName.substr(0, 64) : r.gpuName;
    std::string title = "Bench: " + gpuShort + " / driver " + r.driverVersion + " / LinAlg tier " + std::to_string(r.linalgTier);
    std::string prefix = "https://github.com/" + useRepo + "/issues/new?labels=bench-report&title=" + UrlEncode(title) + "&body=";
    std::vector<char> keep(r.elements.size(), 1);
    auto makeUrl = [&](bool trunc) {
        std::string json = BuildCompactIssueJson(r, keep, trunc);
        std::string body = "OpenNR_Bench report (just click Submit):\n\n" + std::string(3, 96) + "json\n" + json + "\n" + std::string(3, 96) + "\n";
        return prefix + UrlEncode(body);
    };
    std::string url = makeUrl(false);
    if (url.size() <= kMaxIssueUrlLen) { if (outTruncated) *outTruncated = false; return url; }
    while (url.size() > kMaxIssueUrlLen) {
        int best = -1;
        for (size_t i = 0; i < r.elements.size(); i++) {
            if (!keep[i]) continue;
            if (best < 0 || r.elements[i].priority <= r.elements[(size_t)best].priority) best = (int)i;
        }
        if (best < 0) break;
        keep[(size_t)best] = 0;
        url = makeUrl(true);
    }
    if (outTruncated) *outTruncated = true;
    return url;
}

} // namespace opennr_bench
