// ------------------------------------------------------------------ [dmlhost] ONNX Runtime + DirectML in OpenNR_DmlHost.exe
// All calls run on the ORT thread (or in ffxDestroyContext) under g_ortMx, one request at a time.
static HANDLE g_hProc = nullptr, g_hMap = nullptr, g_hReq = nullptr, g_hDone = nullptr; static dmlhost::Shm* g_shm = nullptr;
static int g_hostState = 0, g_hostStarts = 0;   // 0 not started, 1 running, -1 failed
static std::set<Ctx*> g_hostCtx;
static void HostMsgLog(const char* what) {
    if (!g_shm || !g_shm->msg[0]) return;
    g_shm->msg[sizeof g_shm->msg - 1] = 0; std::string m(g_shm->msg); size_t a = 0;
    while (a < m.size()) { size_t b = m.find('\n', a); if (b == std::string::npos) b = m.size(); Log("dml host %s: %s", what, m.substr(a, b - a).c_str()); a = b + 1; }
}
static void HostDropLocked(const char* why) {
    Log("dml host: unusable (%s)%s", why, g_hostStarts < 2 ? " - will try one restart" : "");
    g_hostState = -1;
    if (g_shm) UnmapViewOfFile(g_shm); g_shm = nullptr;
    for (HANDLE* h : { &g_hMap, &g_hReq, &g_hDone, &g_hProc }) if (*h) { CloseHandle(*h); *h = nullptr; }
    for (Ctx* c : g_hostCtx) { c->hostOpen = false; c->hostPath.clear(); }
    g_hostCtx.clear();
}
static bool HostCallLocked(uint32_t cmd, DWORD ms, const char* what) {
    if (g_hostState != 1 || !g_shm) return false;
    ResetEvent(g_hDone); g_shm->status = 0xFFFFFFFFu; g_shm->msg[0] = 0; g_shm->cmd = cmd;
    SetEvent(g_hReq);
    HANDLE hs[2] = { g_hDone, g_hProc };
    const DWORD w = WaitForMultipleObjects(2, hs, FALSE, ms);
    if (w == WAIT_OBJECT_0) { HostMsgLog(what); return g_shm->status == 0; }
    char b[128];
    if (w == WAIT_OBJECT_0 + 1) { DWORD ec = 0; GetExitCodeProcess(g_hProc, &ec); snprintf(b, sizeof b, "process exited with code %lu during %s", ec, what); }
    else snprintf(b, sizeof b, "%s got no answer within %lu ms", what, ms);
    HostDropLocked(b);
    return false;
}
static bool HostStartLocked(ID3D12Device* d) {
    if (g_hostState == 1) return true;
    if (g_hostStarts >= 2) return false;
    g_hostStarts++;
    const std::wstring exe = g_dllDir + L"\\runtime\\OpenNR_DmlHost.exe";
    if (GetFileAttributesW(exe.c_str()) == INVALID_FILE_ATTRIBUTES) { Log("dml host: %ls missing", exe.c_str()); g_hostStarts = 2; g_hostState = -1; return false; }
    wchar_t ns[128], nr[128], nd[128]; dmlhost::Names(GetCurrentProcessId(), ns, nr, nd, 128);
    g_hMap = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(dmlhost::Shm), ns);
    g_shm = g_hMap ? (dmlhost::Shm*)MapViewOfFile(g_hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(dmlhost::Shm)) : nullptr;
    g_hReq = CreateEventW(nullptr, FALSE, FALSE, nr); g_hDone = CreateEventW(nullptr, TRUE, FALSE, nd);
    if (!g_shm || !g_hReq || !g_hDone) { g_hostState = 1; HostDropLocked("shared memory / events failed"); return false; }
    memset(g_shm, 0, sizeof(dmlhost::Shm)); g_shm->magic = dmlhost::kMagic; g_shm->ver = dmlhost::kVer;
    const LUID l = d->GetAdapterLuid();
    wchar_t cmd[MAX_PATH + 96]; swprintf(cmd, MAX_PATH + 96, L"\"%ls\" %lu %lu %ld", exe.c_str(), GetCurrentProcessId(), (unsigned long)l.LowPart, (long)l.HighPart);
    STARTUPINFOW si{}; si.cb = sizeof si; PROCESS_INFORMATION pi{};
    const std::wstring rtDir = g_dllDir + L"\\runtime";
    auto t0 = std::chrono::steady_clock::now();
    if (!CreateProcessW(exe.c_str(), cmd, nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, rtDir.c_str(), &si, &pi)) {
        char b[96]; snprintf(b, sizeof b, "CreateProcess failed (err %lu)", GetLastError()); g_hostState = 1; HostDropLocked(b); return false;
    }
    CloseHandle(pi.hThread); g_hProc = pi.hProcess; g_hostState = 1;
    HANDLE hs[2] = { g_hDone, g_hProc };
    const DWORD w = WaitForMultipleObjects(2, hs, FALSE, 30000);
    if (w != WAIT_OBJECT_0) { HostDropLocked(w == WAIT_OBJECT_0 + 1 ? "helper exited during start" : "helper start timeout"); return false; }
    HostMsgLog("start");
    if (g_shm->status != 0) { HostDropLocked("helper init failed"); return false; }
    Log("dml host: OpenNR_DmlHost.exe pid %lu ready in %.0f ms (adapter LUID %08lx:%08lx)", pi.dwProcessId,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), (unsigned long)l.HighPart, (unsigned long)l.LowPart);
    return true;
}
static bool HostOpenCtxLocked(Ctx* c) {
    g_shm->ctxId = (uint64_t)(uintptr_t)c; g_shm->nBuf = 24;
    for (int i = 0; i < 24; i++) wcsncpy(g_shm->bufName[i], c->shName[i].c_str(), 95);
    wcsncpy(g_shm->fenceIn, c->fInName.c_str(), 95); wcsncpy(g_shm->fenceOut, c->fOutName.c_str(), 95);
    std::wstring outN[NDELTA];
    for (int j = 0; j < 3; j++) {   // delta buffers are created by the host (the writer), opened here
        wchar_t nm[96]; swprintf(nm, 96, L"Local\\OpenNR_%lu_%u_hdelta%d_g%d", GetCurrentProcessId(), c->shSeq, j, g_hostStarts);
        outN[j] = nm; wcsncpy(g_shm->outCreate[j], nm, 95);
    }
    g_shm->outCreateBytes = (uint64_t)MAXW * MAXH * 3 * 4;
    if (!HostCallLocked(dmlhost::CMD_OPEN, 15000, "open buffers")) return false;
    ID3D12Device* nd = c->ort->nat.Get();
    for (int j = 0; j < NDELTA; j++) {
        HANDLE h = nullptr; c->deltaS[j].Reset();
        HRESULT hr = nd->OpenSharedHandleByName(outN[j].c_str(), GENERIC_ALL, &h);
        if (SUCCEEDED(hr)) { hr = nd->OpenSharedHandle(h, IID_PPV_ARGS(&c->deltaS[j])); CloseHandle(h); }
        if (FAILED(hr)) { Log("dml host: opening host output buffer %d failed 0x%08lx", j, (unsigned long)hr); return false; }
    }
    g_hostCtx.insert(c); return true;
}
static void HostCloseCtxLocked(Ctx* c) {   // caller holds g_ortMx
    if (c->hostOpen && g_hostState == 1) { g_shm->ctxId = (uint64_t)(uintptr_t)c; HostCallLocked(dmlhost::CMD_CLOSE, 10000, "close"); }
    c->hostOpen = false; c->hostPath.clear(); g_hostCtx.erase(c);
}
static bool HostLoadStepLocked(Ctx* c, const ModelFile* m) {
    if (c->hostOpen && c->hostPath == m->path && g_hostState == 1) {
        if (!c->netReady.load()) { c->netReady = true; c->SetStatus("running (DML host)"); }
        return true;
    }
    c->netReady = false;
    LoadFail lf; { std::lock_guard<std::mutex> fl(g_failMx); lf = g_loadFail[m->path]; }
    const auto now = std::chrono::steady_clock::now();
    if (lf.count >= 4) { c->SetStatus("load failed 4x (DML host): " + m->net + " (see OpenNR.log)"); return false; }
    if (lf.count > 0 && now < lf.next) return false;
    c->SetStatus("loading " + m->net + " (DML host)");
    ID3D12Device* d = c->ort && c->ort->nat ? c->ort->nat.Get() : c->dev.Get();
    bool ok = HostStartLocked(d);
    if (ok && !c->hostOpen) ok = c->hostOpen = HostOpenCtxLocked(c);
    if (ok) {
        wcsncpy(g_shm->model, m->path.c_str(), 519); g_shm->W = m->w; g_shm->H = m->h; g_shm->ctxId = (uint64_t)(uintptr_t)c;
        auto t0 = std::chrono::steady_clock::now();
        ok = HostCallLocked(dmlhost::CMD_LOAD, 180000, "load");
        if (ok) {
            c->hostIn.clear(); for (int i = 0; i < g_shm->nIn; i++) c->hostIn.push_back(g_shm->inName[i]);
            c->hostOut = g_shm->outName; c->hostVoxC = g_shm->voxC > 0 ? g_shm->voxC : 7; c->hostW = m->w; c->hostH = m->h; c->hostPath = m->path;
            const bool hasVox = std::find(c->hostIn.begin(), c->hostIn.end(), std::string("vox")) != c->hostIn.end();
            { std::lock_guard<std::mutex> l(g_voxMx); g_modelVox[m->path] = hasVox; }
            Log("dml host: %ls ready for ctx %p in %.0f ms (%d inputs%s), host selftest max|d| %.4g non-finite %u", m->path.c_str(), (void*)c,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), g_shm->nIn, hasVox ? ", vox" : "", g_shm->stMaxD, g_shm->stBad);
        }
    }
    if (!ok) {
        static const int kBack[] = { 2, 8, 30, 30 };
        { std::lock_guard<std::mutex> fl(g_failMx); auto& f = g_loadFail[m->path]; f.next = now + std::chrono::seconds(kBack[std::min(f.count, 3)]); f.count++;
          Log("dml host: load failed %d/4 for %ls", f.count, m->path.c_str()); }
        if (g_hostState == -1 && g_hostStarts >= 2 && HostEnv() != 1) { g_hostWanted = false; Log("dml host: unavailable -> back to in-process DirectML (wrong fp16 output in this exe expected)"); }
        c->SetStatus("load failed (DML host): " + m->net + " (see OpenNR.log)");
        return false;
    }
    { std::lock_guard<std::mutex> fl(g_failMx); g_loadFail.erase(m->path); }
    c->sessPath = m->path; c->sessW = m->w; c->sessH = m->h; c->sessNet = m->net; c->SetStatus("running (DML host)"); c->netReady = true;
    return true;
}
static void HostNetStepLocked(Ctx* c, const Settings& st, const ModelFile* m, uint32_t) {
    if (!c->hostOpen || c->hostPath != m->path || !c->markerPtr || g_hostState != 1) return;
    uint32_t done = c->markerPtr[0];
    if (st.sync && c->lastPacked.load()) {
        auto t0 = std::chrono::steady_clock::now();
        while ((done = c->markerPtr[0]) < c->lastPacked.load() && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < 80.0) Sleep(0);
    }
    if (done == 0 || done == c->lastRun) return;
    c->lastRun = done;
    const int slot = done % NIN, W = c->hostW, H = c->hostH;
    if (c->packW[slot] != W || c->packH[slot] != H) return;
    uint64_t pub = c->published.load(); int pubSlot = pub ? int(pub >> 32) - 1 : -1, d = -1;
    for (int i = 0; i < NDELTA; i++) if (i != pubSlot && c->deltaUse[i].load() <= done) { d = i; break; }
    if (d < 0) return;
    const bool needVox = std::find(c->hostIn.begin(), c->hostIn.end(), std::string("vox")) != c->hostIn.end();
    const bool voxLive = needVox && c->voxSlot[slot].load() != 0;
    g_shm->ctxId = (uint64_t)(uintptr_t)c; wcsncpy(g_shm->model, m->path.c_str(), 519); g_shm->W = W; g_shm->H = H; g_shm->voxC = c->hostVoxC;
    g_shm->nIn = (int)std::min<size_t>(c->hostIn.size(), dmlhost::kMaxIn);
    for (int i = 0; i < g_shm->nIn; i++) {
        const std::string& n = c->hostIn[i]; snprintf(g_shm->inName[i], sizeof g_shm->inName[i], "%s", n.c_str());
        g_shm->inBuf[i] = n == "rgb" ? slot : n == "gdepth" ? 4 + slot : n == "vox" ? (voxLive ? 11 + slot : 15) : n == "hist" ? 16 + slot : n == "has" ? 20 + slot : -1;
    }
    snprintf(g_shm->outName, sizeof g_shm->outName, "%s", c->hostOut.c_str()); g_shm->outBuf = 8 + d;
    c->voxUsed = voxLive;
    const int liveN = g_liveN[m->path]; const uint64_t liveAt = liveN == 0 ? 120 : liveN == 1 ? 1800 : ~0ull;
    static const bool chkAll = [] { char e[8] = {}; return GetEnvironmentVariableA("OPENNR_HOST_CHECKALL", e, sizeof e) && e[0] == '1'; }();   // test aid
    g_shm->check = (chkAll || (liveAt != ~0ull && c->processed.load() + 8 >= liveAt)) ? 1u : 0u;   // host reads back its own output (the live-check run and the 7 before it)
    auto t0 = std::chrono::steady_clock::now();
    OrtDevice* od = c->ort;
    // inputs: the pack of 'done' finished on the game queue (marker); signal fIn from the ORT queue, the host queue waits on it
    g_shm->waitIn = ++c->fInV; g_shm->sigOut = ++c->fOutV;
    if (FAILED(od->q->Signal(c->fIn.Get(), g_shm->waitIn))) { Log("dml host: Signal(fIn) failed"); return; }
    bool ok = HostCallLocked(dmlhost::CMD_RUN, 3000, "run");
    if (ok) {   // output: ORT queue waits for the host's fOut, copies deltaS[d] -> delta[d] on this device, CPU waits
        if (!c->hcA) {
            const D3D12_COMMAND_LIST_TYPE qt = od->q->GetDesc().Type;
            if (FAILED(od->nat->CreateCommandAllocator(qt, IID_PPV_ARGS(&c->hcA))) || FAILED(od->nat->CreateCommandList(0, qt, c->hcA.Get(), nullptr, IID_PPV_ARGS(&c->hcL)))) { Log("dml host: copy command list failed"); c->hcA.Reset(); return; }
            c->hcL->Close();
        }
        c->hcA->Reset(); c->hcL->Reset(c->hcA.Get(), nullptr);
        c->hcL->CopyBufferRegion(c->delta[d].Get(), 0, c->deltaS[d].Get(), 0, (UINT64)W * H * 12);
        c->hcL->Close();
        ID3D12CommandList* l[] = { c->hcL.Get() };
        const uint64_t v = ++od->fenceVal;
        ok = SUCCEEDED(od->q->Wait(c->fOut.Get(), c->fOutV));
        if (ok) { od->q->ExecuteCommandLists(1, l); ok = SUCCEEDED(od->q->Signal(od->fence.Get(), v)) && FenceWait(od, v, 2000); }
        if (!ok) Log("dml host: delta copy / fence wait failed (frame %u)", done);
    }
    if (ok && g_shm->check) Log("dml host check frame %u run %llu delta slot %d: host-side readback of its output: non-finite %u, |v|>1e4 %u, sum %08x", done, (unsigned long long)g_shm->sigOut, d, g_shm->chkNonFinite, g_shm->chkHuge, g_shm->chkSum);
    c->runCpuMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) {   // e.g. session evicted by another context: reload next step
        c->hostPath.clear(); c->SetStatus("run failed (DML host, see OpenNR.log)"); return;
    }
    const float gpu = g_shm->gpuMs;
    c->netGpuMs = c->runsTimed ? c->netGpuMs * 0.9f + gpu * 0.1f : gpu; c->netInRunMs = c->netGpuMs.load(); c->runsTimed++;
    c->pendV = 1; c->pendD = d; c->pendFrame = done; c->pendW = W; c->pendH = H; c->pendT0 = t0;
    PublishLocked(c);
    {   // live check on real game inputs, as in NetStep (output of the helper vs ORT CPU in this process)
        char e[8] = {}; const bool off = GetEnvironmentVariableA("OPENNR_DML_LIVECHECK", e, sizeof e) && e[0] == '0';
        int& n = g_liveN[m->path]; const uint64_t at = n == 0 ? 120 : n == 1 ? 1800 : ~0ull;
        if (!off && c->processed >= at) {
            OrtSess tmp; tmp.path = m->path; tmp.w = W; tmp.h = H; tmp.net = m->net; tmp.inNames = c->hostIn; tmp.voxC = c->hostVoxC; tmp.outName = c->hostOut;
            if (LiveCheckLocked(c, &tmp, m, done, slot, d, voxLive, W, H)) n++;
        }
    }
}
