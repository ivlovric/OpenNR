// [genstyle 2026-12-05] OpenNR generative style mode: shared-memory protocol between the plugin (game process)
// and the Python sidecar (sidecar.py, torch XPU: RV5.1 + LCM-LoRA + ControlNet Tile + TAESD).
// The SIDECAR creates the mapping and the two events; the plugin opens them (polls once per second).
// Mirror of this layout: sidecar.py class Hdr (ctypes). Keep both in sync; bump kVersion on any change.
#pragma once
#include <stdint.h>
namespace gstyle {
static const wchar_t* const kShmName = L"Local\\OpenNR_GenStyle_v1";
static const wchar_t* const kEvReq   = L"Local\\OpenNR_GenStyle_v1_req";    // auto-reset: plugin -> sidecar (new input)
static const wchar_t* const kEvDone  = L"Local\\OpenNR_GenStyle_v1_done";   // auto-reset: sidecar -> plugin (result)
constexpr uint32_t kMagic = 0x4C595347u;   // 'GSYL'
constexpr uint32_t kVersion = 1;
constexpr uint32_t kMaxW = 768, kMaxH = 432;
constexpr uint32_t kHdrBytes = 4096;
constexpr uint32_t kInOffset = kHdrBytes;                                  // RGBA8, inW*inH*4 (display-domain sRGB)
constexpr uint32_t kOutOffset = kInOffset + kMaxW * kMaxH * 4;             // float16 RGBA, outW*outH*8 (band-limited residual)
constexpr uint32_t kTotalBytes = kOutOffset + kMaxW * kMaxH * 8;
enum : uint32_t { ST_LOADING = 0, ST_READY = 1, ST_BUSY = 2, ST_ERROR = 3, ST_EXITED = 4 };
#pragma pack(push, 4)
struct Hdr {
    uint32_t magic, version, hdrBytes, totalBytes;          // 0
    uint32_t maxW, maxH, sidecarPid, state;                 // 16
    uint64_t sidecarBeatMs;                                  // 32  GetTickCount64 of the sidecar loop
    uint64_t pluginBeatMs;                                   // 40  GetTickCount64 of the plugin (last dispatch with style on)
    float hz, genMs, avgGenMs, loadPct;                      // 48  results/s (EMA), last gen ms, EMA gen ms, model load progress
    uint32_t quit, resultsTotal, errors, pad0;               // 64  quit: plugin asks the sidecar to exit
    char status[128];                                        // 80
    // ---- params (plugin writes, sidecar reads at every request)
    uint32_t paramSeq, preset, band, seed;                   // 208  band: Gaussian sigma in px at 768 width (4/8/16), scaled with inW
    float strength, cfg, tile, pad1;                         // 224
    char prompt[512];                                        // 240  final positive prompt (preset text or custom)
    char negative[256];                                      // 752
    // ---- input slot (plugin writes pixels first, then the fields, then inSeq)
    uint32_t inSeq, inW, inH, inFrame;                       // 1008
    uint64_t inTickMs;                                       // 1024
    // ---- output slot (sidecar writes pixels first, then the fields, then outSeq = inSeq it answers)
    uint32_t outSeq, outW, outH, outFrame;                   // 1032
    float outMean[4];                                        // 1048 mean residual rgb + luma
    float outGenMs, pad2[3];                                 // 1064
};                                                           // 1080
#pragma pack(pop)
static_assert(sizeof(Hdr) == 1080, "gstyle::Hdr layout");
}
