// Regression [statusdup 2026-12-25]: Status must list only recently dispatched contexts, one block each.
// CPU only. Extracts StatusContextsLocked()/kStatusActiveMs from src/opennr_provider.cpp and runs them on a
// simulated g_ctxs, replaying the Hellblade session of 25 Dec 17:06-17:13 (enable -> disable -> enable, then a new
// context created without destroying the old one, then more toggles).
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <set>
#include <algorithm>

struct Ctx { const char* name; uint64_t lastDispTick = 0; uint32_t processed = 0; };
static std::set<Ctx*> g_ctxs;
static constexpr size_t kMaxLiveCtx = 4;   // same cap as ffxCreateContext

static std::string ReadFile(const std::string& p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }
static std::string Extract(const std::string& src, const std::string& start, const std::string& end) {
    size_t a = src.find(start); if (a == std::string::npos) return "";
    size_t b = src.find(end, a); if (b == std::string::npos) return "";
    return src.substr(a, b - a + end.size());
}

// ---- begin code extracted from src/opennr_provider.cpp ----
EXTRACTED_CODE
// ---- end extracted code ----

static int g_fail = 0;
static void Check(bool ok, const std::string& msg) { printf("%s %s\n", ok ? "PASS" : "FAIL", msg.c_str()); if (!ok) g_fail++; }

static std::vector<std::string> StatusLines() {
    std::vector<std::string> lines;
    for (Ctx* c : StatusContextsLocked()) { lines.push_back(std::string(c->name) + " processed " + std::to_string(c->processed)); }
    return lines;
}
static bool Unique(const std::vector<std::string>& v) { std::set<std::string> s(v.begin(), v.end()); return s.size() == v.size(); }
static std::string Join(const std::vector<std::string>& v) { std::string r; for (auto& s : v) { if (!r.empty()) r += " || "; r += s; } return r; }

int main(int argc, char** argv) {
    const std::string repo = argc > 1 ? argv[1] : "..";
    const std::string src = ReadFile(repo + "/src/opennr_provider.cpp");
    Check(!src.empty(), "read src/opennr_provider.cpp");
    const size_t sec = src.find("a->Section(\"Status\");");
    const size_t secEnd = src.find("Save settings", sec);
    const std::string body = (sec != std::string::npos && secEnd != std::string::npos) ? src.substr(sec, secEnd - sec) : "";
    Check(body.find("for (auto* c : statusCtxs)") != std::string::npos && body.find("for (auto* c : g_ctxs)") == std::string::npos,
          "Status section iterates the filtered context list, not all of g_ctxs");
    const std::string gs = Extract(src, "extern \"C\" __declspec(dllexport) int OpenNR_GetStatusN", "return (int)v.size();");
    Check(gs.find("StatusContextsLocked()") != std::string::npos, "OpenNR_GetStatusN uses the same filtered list");

    Ctx a{ "ctx#1 1920x1080" }, b{ "ctx#2 1366x768" };
    uint64_t t = 100000;
    auto step = [&](uint64_t dt) { t += dt; };
    auto dispatch = [&](Ctx& c) { c.lastDispTick = t; };
    auto checkOne = [&](const char* who, const std::string& when) {
        auto L = StatusLines();
        Check(L.size() == 1 && L[0].rfind(who, 0) == 0 && Unique(L), std::string(when) + ": Status = [" + Join(L) + "]");
        Check(g_ctxs.size() <= kMaxLiveCtx, std::string(when) + ": live contexts " + std::to_string(g_ctxs.size()) + " <= " + std::to_string(kMaxLiveCtx));
    };

    // create #1, enhancer on
    g_ctxs.insert(&a);
    for (int i = 0; i < 60; i++) { step(16); dispatch(a); a.processed++; }
    checkOne("ctx#1", "start, ctx#1 active");

    // toggle enable -> disable -> enable several times on the same context (dispatch continues while disabled)
    for (int k = 0; k < 6; k++) {
        for (int i = 0; i < 120; i++) { step(16); dispatch(a); }                  // disabled: frames still dispatched, net off
        checkOne("ctx#1", "toggle " + std::to_string(k) + " disabled");
        for (int i = 0; i < 120; i++) { step(16); dispatch(a); a.processed++; }   // enabled again
        checkOne("ctx#1", "toggle " + std::to_string(k) + " enabled");
    }

    // disable, then Hellblade recreates the upscaler context at 1366x768 without destroying ctx#1 (log: create #2, live 2, destroyed 0)
    for (int i = 0; i < 60; i++) { step(16); dispatch(a); }
    g_ctxs.insert(&b);
    for (int i = 0; i < 300; i++) { step(16); dispatch(b); if (i > 150) b.processed++; }
    checkOne("ctx#2", "after create #2 (ctx#1 abandoned, processed  > 0)");

    // more toggles on the new context
    for (int k = 0; k < 6; k++) {
        for (int i = 0; i < 120; i++) { step(16); dispatch(b); }
        checkOne("ctx#2", "post-switch toggle " + std::to_string(k) + " disabled");
        for (int i = 0; i < 120; i++) { step(16); dispatch(b); b.processed++; }
        checkOne("ctx#2", "post-switch toggle " + std::to_string(k) + " enabled");
    }

    // Cyberpunk case: two contexts kept alive and the older one resumes dispatching -> only the resumed one is listed
    for (int i = 0; i < 300; i++) { step(16); dispatch(a); a.processed++; }
    checkOne("ctx#1", "older context resumed (CP RR off)");

    // two contexts dispatched in the same period (both active) -> both listed, no duplicates
    dispatch(b);
    { auto L = StatusLines(); Check(L.size() == 2 && Unique(L), "both contexts active: Status = [" + Join(L) + "]"); }

    printf("STATUS_DUP %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
