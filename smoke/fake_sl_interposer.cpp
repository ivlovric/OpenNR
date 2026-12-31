// [posecap] fake sl.interposer.dll for the pose smoke: exports slSetConstants / slEvaluateFeature with the real Streamline signatures,
// so opennr_posesmoke.exe imports them through its IAT exactly like Cyberpunk2077.exe does. slEvaluateFeature calls the harness callback
// (which records the ffxDispatch of OpenNR.dll), i.e. the dispatch runs INSIDE slEvaluateFeature as in the game.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define SL_INTERPOSER
#include "sl.h"
static void (*g_cb)(void*) = nullptr; static void* g_ud = nullptr;
static volatile uint32_t g_lastSet = 0;
extern "C" __declspec(dllexport) void fake_sl_set_eval_callback(void (*cb)(void*), void* ud) { g_cb = cb; g_ud = ud; }
SL_API sl::Result slSetConstants(const sl::Constants& values, const sl::FrameToken& frame, const sl::ViewportHandle& viewport) {
    g_lastSet = (uint32_t)frame + (uint32_t)viewport + (values.cameraNear > 0.f ? 1u : 0u); return sl::Result::eOk;
}
SL_API sl::Result slEvaluateFeature(sl::Feature feature, const sl::FrameToken& frame, const sl::BaseStructure** inputs, uint32_t numInputs, sl::CommandBuffer* cmdBuffer) {
    (void)feature; (void)inputs; (void)numInputs; (void)cmdBuffer; (void)(uint32_t)frame;
    if (g_cb) g_cb(g_ud); return sl::Result::eOk;
}
BOOL APIENTRY DllMain(HMODULE, DWORD, LPVOID) { return TRUE; }
