// [voxstab] persistent voxel memory: when to reset (hard cut) and when to keep the memory and coast the pose.
// Shared by the plugin (opennr_provider.cpp) and the stability harness (smoke/voxmemtest_stab.cpp).
//   hard cut  -> fresh state (clear + new depth median): game reset flag, memory just switched on / first frame,
//                no motion vectors, gap > 1 + maxGap frames, aspect change, resolution jump > dynResMax.
//   soft      -> memory kept: 1..maxGap skipped frames (pose extrapolated by the last velocity, then fitted),
//                dynamic-resolution step (no fit possible across resolutions: coast one frame).
//   GPU side (vox_probe.hlsl CSPoseSolve): a failed fit coasts (no voxel writes) until failStreak consecutive fails,
//                cut_detect (depth statistics changed AND the fit disagrees) resets at once.
// VoxStabCfg::on = false reproduces the old strict behaviour (any fail / gap / resolution change resets).
#pragma once
#include <cstdint>
#include <cmath>
#include <algorithm>
#include "vox_probe_host.h"

struct VoxStabCfg {
    bool on = true;              // VoxStab
    int failStreak = 15;          // VoxStabFailStreak: consecutive non-fitted frames before a reset (1 = old behaviour)
    float relMax = 0.20f;        // VoxStabRelMax: fit residual rms / mean depth
    float angMax = 1.0f;         // VoxStabAngMax: rad per frame (old 0.35)
    float transMax = 0.75f;      // VoxStabTransMax: per frame, in units of the depth median (old 0.5)
    float cutRatio = 0.15f;      // VoxStabCutRatio: consistent / reprojected samples below this ...
    float cutDepth = 0.35f;      // VoxStabCutDepth: ... and |mean log depth change| above this (or background share change > 0.25) -> cut
    float cutRel = 0.25f;        // VoxStabCutRel: rel rms above this with >= 256 samples counts as a disagreeing fit too
    int maxGap = 2;              // VoxStabMaxGap: skipped frames tolerated (coast), more -> reset
    float dynResMax = 1.5f;      // VoxStabDynResMax: max width ratio of a dynamic-resolution step (same aspect)
    float aspectTol = 0.02f;     // VoxStabAspectTol: relative aspect change that is a cut
    bool gameResetHard = true;   // VoxStabGameResetHard: the game's reset flag always resets
    VoxStabCfg Effective() const {
        if (on) return *this;
        VoxStabCfg l; l.on = false; l.failStreak = 1; l.relMax = 0.05f; l.angMax = 0.35f; l.transMax = 0.5f;
        l.cutRatio = 0; l.cutDepth = 0; l.cutRel = 0; l.maxGap = 0; l.dynResMax = 1.0f; l.aspectTol = 0; l.gameResetHard = true;
        return l;
    }
};
enum VoxReason { VR_NONE = 0, VR_CUTFLAG, VR_FIRST, VR_NOMV, VR_GAP, VR_RES, VR_NCPU };
// GPU reasons (Pose[PO_REASON]): 0 tracked, 1 hard cut from the CPU, 2 fitfail_streak, 3 cut_detect, 4 coast (fit failed), 5 coast (no fit: res step / ring)
inline const char* VoxReasonStr(int r) {
    static const char* s[] = { "none", "cut_flag", "first", "no_mv", "gap", "res" };
    return r >= 0 && r < VR_NCPU ? s[r] : "?";
}
inline const char* VoxGpuReasonStr(int r) {
    static const char* s[] = { "tracked", "cpu_cut", "fitfail_streak", "cut_detect", "coast_fitfail", "coast_nofit" };
    return r >= 0 && r < 6 ? s[r] : "?";
}
struct VoxStabIn {
    bool gameReset = false, memPrev = false, haveMv = true; uint32_t histCount = 0;
    uint32_t f = 0, prevF = 0, prevW = 0, prevH = 0, w = 0, h = 0;
    bool ringPrevOk = true;      // the hist ring slot of frame f-1 was packed at this resolution
};
struct VoxStabOut { int hard = VR_NONE; bool nofit = false, resStep = false; uint32_t gapExtra = 0; };
inline VoxStabOut VoxStabDecide(const VoxStabCfg& cfgIn, const VoxStabIn& in) {
    const VoxStabCfg c = cfgIn.Effective(); VoxStabOut o;
    if (in.gameReset && c.gameResetHard) { o.hard = VR_CUTFLAG; return o; }
    if (!in.memPrev || (in.histCount < 2 && !in.gameReset)) { o.hard = VR_FIRST; return o; }
    if (!in.haveMv) { o.hard = VR_NOMV; return o; }
    const uint32_t gap = in.f - in.prevF;   // frames since the last probe (1 = continuous)
    if (gap == 0 || gap > 1u + (uint32_t)std::max(c.maxGap, 0)) { o.hard = VR_GAP; return o; }
    if (in.w != in.prevW || in.h != in.prevH) {
        if (!in.prevW || !in.prevH || !in.w || !in.h) { o.hard = VR_RES; return o; }
        const double a0 = (double)in.prevW / in.prevH, a1 = (double)in.w / in.h;
        double s = (double)in.w / in.prevW; if (s < 1) s = 1 / s;
        if (std::fabs(a1 / a0 - 1.0) > c.aspectTol || s > (double)c.dynResMax + 1e-6) { o.hard = VR_RES; return o; }
        o.nofit = true; o.resStep = true;
    }
    if (!in.ringPrevOk) o.nofit = true;
    o.gapExtra = gap - 1;
    return o;
}
inline void VoxStabApply(const VoxStabCfg& cfg, const VoxStabOut& so, VoxProbe::Opts& o) {
    const VoxStabCfg c = cfg.Effective();
    o.cut = so.hard != VR_NONE; o.nofit = so.nofit; o.gapExtra = so.gapExtra;
    o.failStreak = (uint32_t)std::clamp(c.failStreak, 1, 15); o.relMax = c.relMax; o.angMax = c.angMax; o.transMax = c.transMax;
    o.cutRatio = c.cutRatio; o.cutDepth = c.cutDepth; o.cutRel = c.cutRel; o.rayGate = c.on;
}
