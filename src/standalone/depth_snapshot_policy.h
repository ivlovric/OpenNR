#pragma once
#include <cstdint>

// Decision for the DX11 pre-clear depth snapshot (Standalone).
// drawsSinceClear: draws into this depth texture since its previous depth clear (this frame).
// snapshotSegmentDraws: drawsSinceClear of the clear that produced the snapshot currently held this frame.
// snapshotValidThisFrame: a snapshot of this texture was taken earlier in this frame.
//
// Take/replace the snapshot only when this segment has real geometry (>= 10 draws) AND, if a snapshot
// from this frame already exists, only when this segment drew more than the segment that produced it.
// A second clear with no draws in between (drawsSinceClear == 0) therefore keeps the good snapshot,
// and a small late pass (weapon / UI) cannot replace the main-scene snapshot with its own depth.
inline bool DepthSnapshotShouldReplace(uint32_t drawsSinceClear, uint32_t snapshotSegmentDraws, bool snapshotValidThisFrame) {
    if (drawsSinceClear < 10) return false;
    if (snapshotValidThisFrame && drawsSinceClear <= snapshotSegmentDraws) return false;
    return true;
}
