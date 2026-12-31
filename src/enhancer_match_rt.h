// [matchres] Match Input (1:1) runtime: generate + compile enhancer plans for the apply resolution.
#pragma once
#include "enhancer_match_gen.h"
#include <mutex>
#include <thread>
#include <atomic>
#include <filesystem>


struct MatchCompiled {
    int W = 0, H = 0;
    Net::ResMode mode;
    std::vector<InSlot> ins;
    UINT64 rgbOff = 0, depOff = 0, voxOff = 0, voxB = 0, strOff = 0;
};

struct MatchState {
    std::mutex mx;
    std::atomic<int> wantW{0}, wantH{0};
    int stableW = 0, stableH = 0, stableN = 0;
    int activeW = 0, activeH = 0; // 0 = base 1080p path
    bool building = false;
    int buildW = 0, buildH = 0;
    bool compilerMissing = false;
    std::map<uint64_t, std::shared_ptr<MatchCompiled>> cache;
    std::map<uint64_t, int> failed;
    std::shared_ptr<MatchCompiled> ready;
    std::wstring dxcDir;
    std::thread worker;
};
static MatchState g_match;

static uint64_t MatchKey(int w, int h) { return (uint64_t(uint32_t(w)) << 32) | uint32_t(h); }

static std::wstring SelfDir() {
    HMODULE m = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)&SelfDir, &m);
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(m, buf, MAX_PATH);
    std::wstring p(buf);
    auto s = p.find_last_of(L"\\/");
    return s == std::wstring::npos ? L"." : p.substr(0, s);
}

static bool FindDxc(std::wstring& dir) {
    std::wstring self = SelfDir();
    std::vector<std::wstring> cands = {
        self + L"\\runtime\\dxc",
        self + L"\\OpenNR\\runtime\\dxc",
        self + L"\\dxc"
    };
    for (auto& c : cands) {
        if (GetFileAttributesW((c + L"\\dxc.exe").c_str()) != INVALID_FILE_ATTRIBUTES &&
            GetFileAttributesW((c + L"\\dxcompiler.dll").c_str()) != INVALID_FILE_ATTRIBUTES) { dir = c; return true; }
    }
    return false;
}

static bool RunDxc(const std::wstring& dxcDir, const std::wstring& args, const std::wstring& cwd) {
    std::wstring cmd = L"\"" + dxcDir + L"\\dxc.exe\" " + args;
    STARTUPINFOW si{}; si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> cl(cmd.begin(), cmd.end()); cl.push_back(0);
    if (!CreateProcessW(nullptr, cl.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, cwd.c_str(), &si, &pi)) return false;
    WaitForSingleObject(pi.hProcess, 120000);
    DWORD code = 1; GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    return code == 0;
}

static bool ReadBlend(const std::string& planDir, double& blend, double& bmax) {
    blend = 0.44026482105255127; bmax = 1.0;
    std::ifstream f(planDir + "model_info.json");
    if (!f) return false;
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto grab = [&](const char* key, double& out) {
        auto p = s.find(key);
        if (p == std::string::npos) return;
        p = s.find(':', p);
        if (p == std::string::npos) return;
        out = atof(s.c_str() + p + 1);
    };
    grab("\"blend_scale\"", blend);
    grab("\"bmax\"", bmax);
    return true;
}

static bool WriteText(const std::wstring& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary);
    if (!f) return false;
    f.write(s.data(), (std::streamsize)s.size());
    return (bool)f;
}

static bool CompileMatch(Net& N, int W, int H, std::shared_ptr<MatchCompiled>& out, std::string& logOut) {
    std::wstring dxc;
    if (!FindDxc(dxc)) { AppendMsg(logOut, "match input: dxc not found, staying on 1080p"); return false; }
    double blend = 0, bmax = 1;
    ReadBlend(N.planDir, blend, bmax);
    enhgen::Plan P;
    if (!enhgen::Generate(W, H, blend, bmax, P)) { AppendMsg(logOut, "match input: generator failed %s", P.err.c_str()); return false; }
    if (P.arenaB > N.arenaB || P.ioB > N.ioB) { AppendMsg(logOut, "match input: plan %dx%d exceeds 1080p buffers", W, H); return false; }

    std::wstring root;
    root = SelfDir() + L"\\match_tmp";
    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    std::wstring dir = root + L"\\" + std::to_wstring(W) + L"x" + std::to_wstring(H);
    std::filesystem::create_directories(dir + L"\\hlsl", ec);
    auto wp = [&](const std::wstring& rel, const std::string& s) { return WriteText(dir + L"\\" + rel, s); };
    wp(L"hlsl\\zero.hlsl", P.zeroHLSL);
    struct Job { std::wstring src, dst, prof; bool lin; };
    std::vector<Job> jobs;
    jobs.push_back({ L"hlsl\\zero.hlsl", L"zero.cso", N.usedSm610 ? L"cs_6_10" : L"cs_6_2", false });
    for (auto& o : P.ops) {
        auto hlslName = [](std::string c) { auto p = c.rfind(".cso"); if (p != std::string::npos) c.replace(p, 4, ".hlsl"); return std::wstring(c.begin(), c.end()); };
        if (o.kind == "conv") {
            std::string use = N.usedSm610 ? o.csoL : o.csoP;
            std::string src = N.usedSm610 ? o.hlslL : o.hlslP;
            wp(L"hlsl\\" + hlslName(use), src);
            jobs.push_back({ L"hlsl\\" + hlslName(use), std::wstring(use.begin(), use.end()), N.usedSm610 ? L"cs_6_10" : L"cs_6_2", N.usedSm610 });
        } else {
            wp(L"hlsl\\" + hlslName(o.csoL), o.hlslL);
            jobs.push_back({ L"hlsl\\" + hlslName(o.csoL), std::wstring(o.csoL.begin(), o.csoL.end()), N.usedSm610 ? L"cs_6_10" : L"cs_6_2", false });
        }
    }
    std::wstring inc = dxc + L"\\hlsl";
    if (GetFileAttributesW((inc + L"\\dx\\linalg.h").c_str()) == INVALID_FILE_ATTRIBUTES) {
        std::wstring alt = dxc + L"\\..\\..\\include\\hlsl";
        if (GetFileAttributesW((alt + L"\\dx\\linalg.h").c_str()) != INVALID_FILE_ATTRIBUTES) inc = alt;
    }
    // linalg.h shipped beside dxc in hlsl\dx
    std::atomic<int> fail{0};
    auto runOne = [&](const Job& j) {
        std::wstring args = L"-nologo -T " + j.prof + L" -E CSMain -enable-16bit-types -HV 2021 -O3 ";
        if (j.lin) args += L"-I \"" + inc + L"\" ";
        args += L"\"" + j.src + L"\" -Fo \"" + j.dst + L"\"";
        if (!RunDxc(dxc, args, dir)) fail++;
    };
    const int NT = 6;
    std::vector<std::thread> pool;
    std::atomic<size_t> next{0};
    for (int t = 0; t < NT; t++) pool.emplace_back([&] {
        for (;;) {
            size_t i = next.fetch_add(1);
            if (i >= jobs.size()) break;
            runOne(jobs[i]);
        }
    });
    for (auto& th : pool) th.join();
    if (fail.load()) { AppendMsg(logOut, "match input: %d shader compiles failed for %dx%d", fail.load(), W, H); return false; }

    auto mk = [&](const std::string& cso, ComPtr<ID3D12PipelineState>& pso) {
        std::vector<unsigned char> bl;
        std::wstring path = dir + L"\\" + std::wstring(cso.begin(), cso.end());
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        bl.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
        p.pRootSignature = g_st.rs.Get();
        p.CS.pShaderBytecode = bl.data(); p.CS.BytecodeLength = bl.size();
        return SUCCEEDED(g_st.dev->CreateComputePipelineState(&p, IID_PPV_ARGS(&pso)));
    };
    auto C = std::make_shared<MatchCompiled>();
    C->W = W; C->H = H;
    C->mode.arenaB = P.arenaB; C->mode.outOff = P.outOff; C->mode.outB = P.outB; C->mode.zeroGroups = P.zeroGroups;
    if (!mk("zero.cso", C->mode.zpso)) { AppendMsg(logOut, "match input: zero PSO failed"); return false; }
    const std::string& plan = N.usedSm610 ? P.planLinalg : P.planPlain;
    std::istringstream ss(plan);
    std::string line;
    while (std::getline(ss, line)) {
        std::istringstream ls(line); std::string k; ls >> k;
        if (k == "op") {
            Op o; ls >> o.name >> o.kind >> o.cso >> o.groups >> o.macs;
            if (!mk(o.cso, o.pso)) { AppendMsg(logOut, "match input: PSO %s failed", o.cso.c_str()); return false; }
            C->mode.ops.push_back(o);
        }
    }
    C->mode.loaded = true;
    std::istringstream io(P.ioLayout);
    while (std::getline(io, line)) {
        std::istringstream ls(line); std::string k; ls >> k;
        if (k == "in") {
            InSlot x; ls >> x.name >> x.off >> x.bytes; C->ins.push_back(x);
            if (x.name == "rgb") C->rgbOff = x.off;
            else if (x.name == "gdepth") C->depOff = x.off;
            else if (x.name == "vox") { C->voxOff = x.off; C->voxB = x.bytes; }
            else if (x.name == "strength") C->strOff = x.off;
        }
    }
    std::filesystem::remove_all(dir, ec);
    out = C;
    AppendMsg(logOut, "match input: compiled %dx%d (%zu ops, arena %.1f MB)", W, H, C->mode.ops.size(), P.arenaB / 1048576.0);
    return true;
}



