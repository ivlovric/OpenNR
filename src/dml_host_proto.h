// [dmlhost 2026-11-28] OpenNR <-> OpenNR_DmlHost.exe protocol (shared memory + 2 events, one request at a time).
// Why: the Intel driver applies an application profile to HogwartsLegacy.exe that breaks every DirectML fp16 kernel in
// that process (even a lone fp32->fp16->fp32 Cast returns 0). The host runs ORT/DirectML in a process with its own name
// on the same GPU; input/output buffers are D3D12 shared resources (named NT handles), so no data is copied.
#pragma once
#include <cstdint>
namespace dmlhost {
constexpr uint32_t kMagic = 0x4F4E5248u, kVer = 1;
constexpr int kMaxBuf = 32, kMaxIn = 8;
enum Cmd : uint32_t { CMD_NONE = 0, CMD_OPEN = 1, CMD_LOAD = 2, CMD_RUN = 3, CMD_CLOSE = 4, CMD_QUIT = 9,
    CMD_TEST_REMOVE = 10 };   // [switchfix] test only: LinAlg host calls ID3D12Device5::RemoveDevice when OPENNR_LINALG_TESTCMDS=1
constexpr uint32_t ST_OK = 0, ST_FAIL = 1, ST_DEVICE_LOST = 2;   // [switchfix] Shm::status; DEVICE_LOST = the helper's D3D12 device is removed, restart the helper
struct Shm {
    uint32_t magic, ver, cmd, status;   // status 0 = ok
    uint64_t ctxId;
    uint32_t nBuf, pad0;
    wchar_t bufName[kMaxBuf][96];
    wchar_t model[520];
    int32_t W, H, voxC, nIn;
    char inName[kMaxIn][32]; char outName[64];
    int32_t inBuf[kMaxIn];   // -1 = CPU scalar 1.0 (strength)
    int32_t outBuf, pad1;
    float runMs, gpuMs, stMaxD, stMs; uint32_t stBad, pad2;
    uint32_t check, chkNonFinite, chkHuge, chkSum;
    wchar_t fenceIn[96], fenceOut[96];   // shared fences: host queue waits fenceIn >= waitIn before the run, signals fenceOut = sigOut after it
    uint64_t waitIn, sigOut;
    wchar_t outCreate[3][96]; uint64_t outCreateBytes;   // output buffers CREATED by the host (writer) and opened by the plugin   // check=1: host reads its output back (own device) and reports these
    char msg[2048];
};
inline void Names(uint32_t pid, wchar_t* shm, wchar_t* req, wchar_t* done, size_t n) {
    swprintf(shm, n, L"Local\\OpenNR_DmlHost_%u_shm", pid); swprintf(req, n, L"Local\\OpenNR_DmlHost_%u_req", pid); swprintf(done, n, L"Local\\OpenNR_DmlHost_%u_done", pid);
}
}
