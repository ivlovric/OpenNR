// Regression [prey-depth-snapshot]: CPU-only logic test, no GPU.
// Replays the DX11 pre-clear snapshot decision for: clear, scene draws, clear, clear again with no draws.
// The old rule (cumulative draws >= drawsAtSnapshot) overwrote the good snapshot with the cleared texture.
#include "standalone/depth_snapshot_policy.h"
#include <cstdio>
#include <cstdint>

struct Tex {
    uint32_t draws = 0;            // cumulative draws this frame
    uint32_t drawsAtSnapshot = 0;
    uint32_t drawsSinceClear = 0;
    uint32_t snapshotSegmentDraws = 0;
    bool snapshotValid = false;
    int content = 0;               // 0 = cleared (reversed-Z zero), 1 = scene, 2 = small late pass
    int snapshot = -1;             // content stored in the snapshot, -1 = none
};

static bool OldRule(uint32_t draws, uint32_t drawsAtSnapshot) {
    return draws >= 10 && draws >= drawsAtSnapshot;
}

static void Draw(Tex& t, uint32_t n, int content) {
    t.draws += n;
    t.drawsSinceClear += n;
    t.content = content;
}

static void ClearOld(Tex& t) {
    if (OldRule(t.draws, t.drawsAtSnapshot)) {
        t.drawsAtSnapshot = t.draws;
        t.snapshot = t.content;
    }
    t.content = 0;
}

static void ClearNew(Tex& t) {
    const uint32_t seg = t.drawsSinceClear;
    t.drawsSinceClear = 0;
    if (DepthSnapshotShouldReplace(seg, t.snapshotSegmentDraws, t.snapshotValid)) {
        t.drawsAtSnapshot = t.draws;
        t.snapshotSegmentDraws = seg;
        t.snapshotValid = true;
        t.snapshot = t.content;
    }
    t.content = 0;
}

static int g_fail = 0;
static void Check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) g_fail = 1;
}

int main() {
    // Case 1: clear, scene, clear (snapshot), clear again without draws.
    Tex oldT, newT;
    ClearOld(oldT); ClearNew(newT);
    Draw(oldT, 400, 1); Draw(newT, 400, 1);
    ClearOld(oldT); ClearNew(newT);
    Check(oldT.snapshot == 1 && newT.snapshot == 1, "first clear after the scene snapshots the scene depth (old and new)");
    ClearOld(oldT); ClearNew(newT);
    std::printf("  old logic after second clear without draws: snapshot content = %d (1 = scene, 0 = cleared)\n", oldT.snapshot);
    std::printf("  new logic after second clear without draws: snapshot content = %d (1 = scene, 0 = cleared)\n", newT.snapshot);
    Check(oldT.snapshot == 0, "old logic loses the scene depth on the second clear (reproduces the bug)");
    Check(newT.snapshot == 1, "new logic keeps the scene depth on the second clear");

    // Case 2: small late pass (weapon) drawn into the same depth, then cleared.
    Tex oldL, newL;
    ClearOld(oldL); ClearNew(newL);
    Draw(oldL, 400, 1); Draw(newL, 400, 1);
    ClearOld(oldL); ClearNew(newL);
    Draw(oldL, 30, 2); Draw(newL, 30, 2);
    ClearOld(oldL); ClearNew(newL);
    std::printf("  late pass: old snapshot = %d, new snapshot = %d (1 = scene, 2 = late pass)\n", oldL.snapshot, newL.snapshot);
    Check(newL.snapshot == 1, "new logic keeps the main-scene snapshot over a smaller late pass");

    // Case 3: a later segment with more draws than the stored one replaces the snapshot (same as before).
    Tex big;
    ClearNew(big);
    Draw(big, 50, 2);
    ClearNew(big);
    Draw(big, 400, 1);
    ClearNew(big);
    Check(big.snapshot == 1, "new logic replaces a smaller earlier snapshot with a larger later segment");

    // Case 4: single clear after the scene, the common case, unchanged.
    Tex one;
    ClearNew(one);
    Draw(one, 400, 1);
    ClearNew(one);
    Check(one.snapshot == 1, "single clear after the scene still snapshots the scene depth");

    // Case 5: fewer than 10 draws never snapshots.
    Tex few;
    ClearNew(few);
    Draw(few, 5, 1);
    ClearNew(few);
    Check(few.snapshot == -1, "fewer than 10 draws does not snapshot");

    if (g_fail) { std::printf("PREY_DEPTH_SNAPSHOT FAIL\n"); return 1; }
    std::printf("PREY_DEPTH_SNAPSHOT PASS\n");
    return 0;
}
