// OpenNR voxel probe (9 ch since R26: vox9.py ch7 mean hit dist, ch8 facing; 7-ch models read the first 7 planes; 1/8 res) computed in the plugin from the packed net inputs.
// Port of voxel_rt/shaders/vrt_*.hlsl (bit-level spec: abl_code/voxel_ref_snap.py) in the exact
// configuration the training features were made with (abl_code/voxfeat_pairs.py):
//   one frame, fresh state every frame (no voxel memory, no temporal history), identity pose, fovy 60 deg,
//   depth metres = zl / median(zl[zl < 0.999]) * 3, background (zl >= 0.999) = 200 m, colour = clip(rgb,0,1)^2.2,
//   baseline write (no coarse clipmaps), 8 rays, trace frame index 0, 2 a-trous filter passes, output rounded to fp16.
// zl is the ReShade-linearised depth the pack pass also feeds the net (as gdepth = log2(1+1000 zl)/log2(1001)).
// Root signature: b0 = 32 root constants ([voxstab] +4), u0..u11 = root UAVs (raw buffers). All passes are entry points of this file.
#define N_      64
#define NC_     3
#define BRICK_  4
#define NB_     16
#define N3_     262144
#define NB3_    4096
#define FP_     4096.0
#define LMAX_   64.0
#define ALPHA_MIN_ 0.05
#define WMAX_   64.0
#define CARVE_DECAY_ 0.25
#define CARVE_KILL_  0.1
#define MAX_STEPS_ 160
#define TMAX_   15.0
#define EPS_    1e-4
#define KMAX_   8
#define FOOT_MARGIN_ 0.02
#define EDGE_PLANE_TOL_ 0.15
#define EDGE_MAXLEN_ 3.0
#define EDGE_MAXSTEPS_ 32
#define PI_     3.14159265358979
#define GAUSS_FLAG_ 512u   // [gauss] OffscreenMemory=Gauss (see the [gauss] block)
// [hdrvox] Flags 64: HDR voxel write (inverse of the plugin's net-domain tonemap, linear, exposure-normalised, capped at LMAXH_)
//          Flags bits 7..8: tonemap of the net domain (0 ACES fit, 1 Reinhard, 2 none). Probe E (ch0..2) -> log(1+E) at the output.
#define LMAXH_  8.0
#define VS0_    0.1
#define INF_    asfloat(0x7f800000)
#define LOG2_1001 9.967226258835993
// median histogram layout (uint index into Hist)
#define H1_   0
#define H2A_  65536
#define H2B_  131072
#define HR_   196608      // +0 count, +1 bin1, +2 rank1, +3 bin2, +4 rank2, +5 median (float bits), +6 used fallback
#define HTOT_ 196624

cbuffer VP : register(b0)
{
    uint  W, H, W4, H4;
    uint  W8, H8, FrameIdx, RRays;
    float3 cCamPos;  float cTh;
    float3 cCamRight; float Asp;
    float3 cCamUp;   uint FiltStep;
    float3 cCamFwd;  uint FiltLast;
    uint  ZeroCount, Flags, Slots, ThGameBits;   // [voxmem] Flags: 1 memory, 2 cut/reset, 4 debug view (memory), 8 debug view (3rd person)
                                                 // [voxstab] 16 no fit possible this frame (coast), 32 rotation-invariant (ray length) correspondence gate
    float RelMax, AngMax, TransMax; uint Misc;   // [voxstab] fit limits; Misc: failStreak 4b | gapExtra 4b | cutRatio*255 | cutDepth*100 | cutRel*100
};
// [voxmem] camera of this frame: training identity pose (cbuffer) or, in memory mode, the estimated world pose (Pose buffer)
static float3 CamPos, CamRight, CamUp, CamFwd; static float Th;

RWByteAddressBuffer NetRgb  : register(u0);   // W*H*3 f32 NCHW, sRGB 0..1 (the net's rgb input)
RWByteAddressBuffer NetDep  : register(u1);   // W*H f32 gdepth (the net's gdepth input)
RWByteAddressBuffer Pos4    : register(u2);   // W4*H4 float4 (P.xyz, z or 0)
RWByteAddressBuffer Nrm4    : register(u3);   // W4*H4 float4 (n.xyz, 0)
RWByteAddressBuffer Accum   : register(u4);   // NC*N3 uint4
RWByteAddressBuffer Vox     : register(u5);   // NC*N3 float4 (L.rgb, w)
RWByteAddressBuffer VKey    : register(u6);   // NC*N3 uint
RWByteAddressBuffer Brick   : register(u7);   // NC*NB3 uint4 (occ, known, key, 0)
RWByteAddressBuffer Probe   : register(u8);   // W8*H8 * 3 float4 ([R26] +hitdist,facing)
RWByteAddressBuffer FSrc    : register(u9);   // W8*H8*9 f32 NHWC (temporal output / filter input)
RWByteAddressBuffer FDst    : register(u10);  // W8*H8*9 f32 NHWC, or NCHW [9,H8,W8] when FiltLast (the net's vox input)
RWByteAddressBuffer Hist    : register(u11);  // HTOT_ uint
RWByteAddressBuffer Pose    : register(u12);  // [voxmem] 40 floats: pos, right, up, fwd, valid, relRms, n, age, resets, fails, hasPrev (+[voxstab] 19..36)
RWByteAddressBuffer Parts   : register(u13);  // [voxmem] per-group pose sums (18 floats, [voxstab] +5 cut statistics)
RWByteAddressBuffer Dbg     : register(u14);  // [voxmem] W*H uint debug image (depth20 | rgb444), 0xffffffff = empty
ByteAddressBuffer   HistRing : register(t0);  // [voxmem] plugin hist ring: NHIST * W*H float4 (mv uv, gdepth, 0)

#define PO_VALID 12
#define PO_REL 13
#define PO_N 14
#define PO_AGE 15
#define PO_RESETS 16
#define PO_FAILS 17
#define PO_HASPREV 18
// [voxstab] 19..22 velocity quaternion (w,x,y,z) and 25..27 velocity translation of the last fitted frame (cam(cur) -> cam(prev)),
// 23 consecutive non-fitted frames, 24 frozen median, 28 coasting this frame, 29 reason (0 tracked, 1 cpu cut, 2 fitfail_streak,
// 3 cut_detect, 4 coast fit failed, 5 coast no fit), 30..33 counters (cut_detect, fitfail_streak, coasted, cpu cuts), 34..36 cut statistics
#define PO_VQ 19
#define PO_STREAK 23
#define PO_VT 25
#define PO_COAST 28
#define PO_REASON 29
#define PO_CUTDET 30
#define PO_STRKRES 31
#define PO_COASTED 32
#define PO_HARD 33
#define PO_RATIO 34
#define PO_DLOG 35
#define PO_DBG 36
#define CUT_BG_ 0.25
float PoseF(uint k) { return asfloat(Pose.Load(k * 4)); }
void LoadCam()
{
    CamPos = cCamPos; CamRight = cCamRight; CamUp = cCamUp; CamFwd = cCamFwd; Th = cTh;
    if (Flags & 1)
    {
        CamPos = float3(PoseF(0), PoseF(1), PoseF(2)); CamRight = float3(PoseF(3), PoseF(4), PoseF(5));
        CamUp = float3(PoseF(6), PoseF(7), PoseF(8)); CamFwd = float3(PoseF(9), PoseF(10), PoseF(11));
        Th = asfloat(ThGameBits);
    }
}
// memory kept from earlier frames (pose tracked) -> skip the fresh-state clear and keep the frozen depth median
bool Fresh() { return (Flags & 1) == 0 || PoseF(PO_VALID) < 0.5; }
// [voxstab] memory kept but the pose of this frame is extrapolated: no voxel writes, no carving
bool Coasting() { return (Flags & 1) != 0 && PoseF(PO_COAST) > 0.5; }
float  VS(int c) { return VS0_ * (float)(1u << (uint)c); }
int3   BoxMin(int c) { float b = (float)BRICK_ * VS(c); return (int3)floor(CamPos / b) * BRICK_ - N_ / 2; }
bool   InBox(int c, int3 v) { int3 r = v - BoxMin(c); return all(r >= 0) && all(r < N_); }
uint   SlotIndex(int c, int3 v) { int3 s = v & (N_ - 1); return (uint)c * N3_ + (uint)((s.z * N_ + s.y) * N_ + s.x); }
uint   BrickIndex(int c, int3 v) { int3 b = (v & (N_ - 1)) >> 2; return (uint)c * NB3_ + (uint)((b.z * NB_ + b.y) * NB_ + b.x); }
uint   PackKey(int3 v) { return (uint)(v.x & 1023) | ((uint)(v.y & 1023) << 10) | ((uint)(v.z & 1023) << 20) | (1u << 30); }
float4 Ld4(RWByteAddressBuffer b, uint i) { return asfloat(b.Load4(i * 16)); }
void   St4(RWByteAddressBuffer b, uint i, float4 v) { b.Store4(i * 16, asuint(v)); }
float4 LdVox(uint gi) { return Ld4(Vox, gi); }
void   StVox(uint gi, float4 v) { St4(Vox, gi, v); }
float  Lum(float3 c) { return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z; }

// ---- inputs (training recipe of voxfeat_pairs.py)
float ZlAt(uint i)          // linear 0..1 depth back from the packed gdepth
{
    float g = asfloat(NetDep.Load(i * 4));
    return (exp2(g * LOG2_1001) - 1.0) / 1000.0;
}
bool  ZlOk(float zl) { return zl < 0.999; }
float Median() { return asfloat(Hist.Load((HR_ + 5) * 4)); }
float DepthM(uint i)
{
    float zl = ZlAt(i);
    return ZlOk(zl) ? zl / max(Median(), 1e-4) * 3.0 : 200.0;
}
bool HdrMode() { return (Flags & 64u) != 0; }
// [hdrvox] same curves as opennr.hlsl (toDisplay / fromDisplay)
float3 SrgbEotf(float3 s) { s = saturate(s); return float3(s.x <= 0.04045 ? s.x / 12.92 : pow((s.x + 0.055) / 1.055, 2.4),
                                                            s.y <= 0.04045 ? s.y / 12.92 : pow((s.y + 0.055) / 1.055, 2.4),
                                                            s.z <= 0.04045 ? s.z / 12.92 : pow((s.z + 0.055) / 1.055, 2.4)); }
float3 AcesInv(float3 y) { y = min(saturate(y), 0.999); float3 a = 2.51 - 2.43 * y, b = 0.03 - 0.59 * y; return (-b + sqrt(max(b * b + 4.0 * a * 0.14 * y, 0))) / max(2.0 * a, 1e-6); }
float3 ColorL(uint i)
{
    uint n = W * H;
    float3 s = float3(asfloat(NetRgb.Load(i * 4)), asfloat(NetRgb.Load((n + i) * 4)), asfloat(NetRgb.Load((2 * n + i) * 4)));
    if (HdrMode() && (Flags & 1024u)) return min(max(s, 0.0), LMAXH_);   // [hdrvox2] u0 = raw exposure-normalised linear HDR (Tonemap = None: NetRgb is clipped at 1)
    s = saturate(s);
    if (HdrMode())
    {
        uint tm = (Flags >> 7) & 3u;
        float3 t = SrgbEotf(s);
        float3 c = (tm == 0u) ? AcesInv(t) : (tm == 1u) ? min(t, 0.999) / (1.0 - min(t, 0.999)) : t;
        return min(max(c, 0.0), LMAXH_);
    }
    return float3(s.x > 0 ? pow(s.x, 2.2) : 0.0, s.y > 0 ? pow(s.y, 2.2) : 0.0, s.z > 0 ? pow(s.z, 2.2) : 0.0);
}

float3 Unproject(float px, float py, float z)
{
    float ndx = (2.0 * (px + 0.5) / (float)W - 1.0) * Th * Asp;
    float ndy = (1.0 - 2.0 * (py + 0.5) / (float)H) * Th;
    float3 d = CamFwd + ndx * CamRight + ndy * CamUp;
    return CamPos + z * d;
}

bool SeenFree(float3 C, float r)
{
    float3 rel = C - CamPos;
    float zc = dot(rel, CamFwd);
    if (!(zc > r + 0.05)) return false;
    float px = ((dot(rel, CamRight) / zc) / (Th * Asp) + 1.0) * 0.5 * (float)W4 - 0.5;
    float py = (1.0 - (dot(rel, CamUp) / zc) / Th) * 0.5 * (float)H4 - 0.5;
    int ix = (int)floor(px + 0.5), iy = (int)floor(py + 0.5);
    float rpx = r / (zc * 2.0 * Th / (float)H4);
    int k = (int)ceil(rpx);
    if (k > KMAX_ || ix - k < 0 || ix + k >= (int)W4 || iy - k < 0 || iy + k >= (int)H4) return false;
    float zmin = INF_;
    for (int dy = -k; dy <= k; dy++)
        for (int dx = -k; dx <= k; dx++)
        {
            float zz = Ld4(Pos4, (uint)((iy + dy) * (int)W4 + ix + dx)).w;
            zmin = min(zmin, zz > 0.0 ? zz : INF_);
        }
    return zc + r + FOOT_MARGIN_ * zc < zmin;
}

// ---- pass 0: fresh state (keys, bricks, accumulators, median histograms)
[numthreads(64, 1, 1)]
void CSClear(uint3 id : SV_DispatchThreadID)
{
    uint gi = id.x;
    if (!Fresh()) return;
    if (gi < NC_ * N3_) { VKey.Store(gi * 4, 0u); Accum.Store4(gi * 16, uint4(0, 0, 0, 0)); }
    if (gi < NC_ * NB3_) Brick.Store4(gi * 16, uint4(0, 0, 0, 0));
    if (gi < HTOT_) Hist.Store(gi * 4, 0u);
}
// zero FDst[0..ZeroCount) dwords (zero vox tensor for the off switch)
[numthreads(64, 1, 1)]
void CSZero(uint3 id : SV_DispatchThreadID)
{
    if (id.x < ZeroCount) FDst.Store(id.x * 4, 0u);
}

// ---- median of zl over valid pixels (exact, 2-level radix select on the float bits; even n -> mean of the two middle)
[numthreads(8, 8, 1)]
void CSHist1(uint3 id : SV_DispatchThreadID)
{
    if (!Fresh()) return;
    if (id.x >= W || id.y >= H) return;
    float zl = ZlAt(id.y * W + id.x);
    if (!ZlOk(zl)) return;
    uint b = asuint(max(zl, 0.0));
    Hist.InterlockedAdd((H1_ + (b >> 16)) * 4, 1u);
    Hist.InterlockedAdd((HR_ + 0) * 4, 1u);
}
groupshared uint gsSum[1024];
groupshared uint gsRes[4];
void FindRank(uint base, uint k, uint tid, uint outSlot)
{
    uint s = 0;
    for (uint i = 0; i < 64; i++) s += Hist.Load((base + tid * 64 + i) * 4);
    gsSum[tid] = s;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        uint acc = 0;
        for (uint t = 0; t < 1024; t++) { uint v = gsSum[t]; gsSum[t] = acc; acc += v; }
    }
    GroupMemoryBarrierWithGroupSync();
    uint start = gsSum[tid];
    if (k >= start && k < start + s)
    {
        uint acc = start;
        for (uint j = 0; j < 64; j++)
        {
            uint v = Hist.Load((base + tid * 64 + j) * 4);
            if (k < acc + v) { gsRes[outSlot * 2] = tid * 64 + j; gsRes[outSlot * 2 + 1] = k - acc; break; }
            acc += v;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}
[numthreads(1024, 1, 1)]
void CSSelect1(uint3 gt : SV_GroupThreadID)
{
    if (!Fresh()) return;
    uint tid = gt.x;
    uint n = Hist.Load((HR_ + 0) * 4);
    if (tid == 0) { gsRes[0] = 0; gsRes[1] = 0; gsRes[2] = 0; gsRes[3] = 0; }
    GroupMemoryBarrierWithGroupSync();
    uint k1 = n > 0 ? (n - 1) / 2 : 0, k2 = n / 2;
    FindRank(H1_, k1, tid, 0);
    FindRank(H1_, k2, tid, 1);
    if (tid == 0)
    {
        Hist.Store((HR_ + 1) * 4, gsRes[0]); Hist.Store((HR_ + 2) * 4, gsRes[1]);
        Hist.Store((HR_ + 3) * 4, gsRes[2]); Hist.Store((HR_ + 4) * 4, gsRes[3]);
    }
}
[numthreads(8, 8, 1)]
void CSHist2(uint3 id : SV_DispatchThreadID)
{
    if (!Fresh()) return;
    if (id.x >= W || id.y >= H) return;
    float zl = ZlAt(id.y * W + id.x);
    if (!ZlOk(zl)) return;
    uint b = asuint(max(zl, 0.0)), hi = b >> 16, lo = b & 0xffff;
    if (hi == Hist.Load((HR_ + 1) * 4)) Hist.InterlockedAdd((H2A_ + lo) * 4, 1u);
    if (hi == Hist.Load((HR_ + 3) * 4)) Hist.InterlockedAdd((H2B_ + lo) * 4, 1u);
}
[numthreads(1024, 1, 1)]
void CSSelect2(uint3 gt : SV_GroupThreadID)
{
    if (!Fresh()) return;
    uint tid = gt.x;
    uint n = Hist.Load((HR_ + 0) * 4);
    uint b1 = Hist.Load((HR_ + 1) * 4), r1 = Hist.Load((HR_ + 2) * 4), b2 = Hist.Load((HR_ + 3) * 4), r2 = Hist.Load((HR_ + 4) * 4);
    if (tid == 0) { gsRes[0] = 0; gsRes[1] = 0; gsRes[2] = 0; gsRes[3] = 0; }
    GroupMemoryBarrierWithGroupSync();
    FindRank(H2A_, r1, tid, 0);
    FindRank(H2B_, r2, tid, 1);
    if (tid == 0)
    {
        float v1 = asfloat((b1 << 16) | gsRes[0]), v2 = asfloat((b2 << 16) | gsRes[2]);
        float med = n == 0 ? 0.1 : ((n & 1) ? v1 : (v1 + v2) * 0.5);
        Hist.Store((HR_ + 5) * 4, asuint(med));
        Hist.Store((HR_ + 6) * 4, n == 0 ? 1u : 0u);
    }
}

// ---- pass A: 1/4-res write (baseline write of the reference)
void PAt(int x, int y, out float3 P, out float z)
{
    x = clamp(x, 0, (int)W4 - 1); y = clamp(y, 0, (int)H4 - 1);
    uint px = (uint)x * 4 + 2, py = (uint)y * 4 + 2;
    z = DepthM(py * W + px);
    P = Unproject((float)px, (float)py, z);
}
float3 BlockColor(int x, int y, float zc)
{
    x = clamp(x, 0, (int)W4 - 1); y = clamp(y, 0, (int)H4 - 1);
    float3 s = 0; float cnt = 0;
    for (uint dy = 0; dy < 4; dy++)
        for (uint dx = 0; dx < 4; dx++)
        {
            uint i = ((uint)y * 4 + dy) * W + (uint)x * 4 + dx;
            float z = DepthM(i);
            float m = (abs(z - zc) <= 0.05 * zc) ? 1.0 : 0.0;
            s += ColorL(i) * m; cnt += m;
        }
    return s / max(cnt, 1.0);
}
void Add(int c, int3 v, uint3 q)
{
    if (!InBox(c, v)) return;
    uint a = SlotIndex(c, v) * 16;
    Accum.InterlockedAdd(a + 0, q.x);
    Accum.InterlockedAdd(a + 4, q.y);
    Accum.InterlockedAdd(a + 8, q.z);
    Accum.InterlockedAdd(a + 12, 1u);
}
uint3 Quant(float3 c) { return (uint3)floor(min(c, LMAX_) * FP_ + 0.5); }
[numthreads(8, 8, 1)]
void CSWrite(uint3 id : SV_DispatchThreadID)
{
    LoadCam();
    if (id.x >= W4 || id.y >= H4) return;
    int x = (int)id.x, y = (int)id.y;
    float3 P, Pl, Pr, Pu, Pd; float z, zl, zr, zu, zd;
    PAt(x, y, P, z); PAt(x - 1, y, Pl, zl); PAt(x + 1, y, Pr, zr); PAt(x, y - 1, Pu, zu); PAt(x, y + 1, Pd, zd);
    bool useR = (abs(zr - z) <= abs(zl - z) && x < (int)W4 - 1) || x == 0;
    bool useD = (abs(zd - z) <= abs(zu - z) && y < (int)H4 - 1) || y == 0;
    float3 dxv = useR ? Pr - P : P - Pl;
    float3 dyv = useD ? Pd - P : P - Pu;
    float3 n = cross(dyv, dxv);
    float ln = sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    n = n / max(ln, 1e-12);
    if (dot(CamPos - P, n) < 0) n = -n;
    bool valid = (z > 0) && (ln > 0);
    uint o = id.y * W4 + id.x;
    St4(Pos4, o, float4(P, valid ? z : 0.0));
    St4(Nrm4, o, float4(n, 0));
    if (Flags & GAUSS_FLAG_) return;   // [gauss] the Gaussian path consumes Pos4/Nrm4 in CSGInsert
    if (!valid || Coasting()) return;
    float3 col = BlockColor(x, y, z);
    uint3 q = Quant(col);
    [loop] for (int c = 0; c < NC_; c++)
    {
        float vs = VS(c);
        int3 v = (int3)floor(P / vs);
        Add(c, v, q);
        int3 v2 = (int3)floor((P - n * (0.5 * vs)) / vs);
        if (any(v2 != v)) Add(c, v2, q);
    }
    [loop] for (int e = 0; e < 2; e++)
    {
        int xs = e == 0 ? 1 : 0, ys = e == 0 ? 0 : 1;
        float3 Pn = e == 0 ? Pr : Pd; float zn = e == 0 ? zr : zd;
        bool inner = (x + xs < (int)W4) && (y + ys < (int)H4);
        float3 ev = Pn - P;
        float le = sqrt(ev.x * ev.x + ev.y * ev.y + ev.z * ev.z);
        bool plane = abs(dot(ev, n)) <= EDGE_PLANE_TOL_ * le + 0.02;
        if (!(inner && zn > 0 && plane && le < EDGE_MAXLEN_ && le > 0)) continue;
        float3 cn = BlockColor(x + xs, y + ys, zn);
        [loop] for (int c = 0; c < NC_; c++)
        {
            float vs = VS(c);
            int steps = (int)min(ceil(le / (0.5 * vs)), (float)EDGE_MAXSTEPS_);
            [loop] for (int i = 1; i < steps; i++)
            {
                float tt = (float)i / (float)steps;
                float3 Pi = P + ev * tt;
                float3 ci = col + (cn - col) * tt;
                Add(c, (int3)floor(Pi / vs), Quant(ci));
            }
        }
    }
}

// ---- pass B: resolve (EMA of this frame's atomics, carving)
[numthreads(64, 1, 1)]
void CSResolve(uint3 id : SV_DispatchThreadID)
{
    LoadCam();
    uint gi = id.x;
    if (gi >= NC_ * N3_) return;
    int c = (int)(gi / N3_); uint s = gi - (uint)c * N3_;
    int3 sv = int3((int)(s & 63), (int)((s >> 6) & 63), (int)(s >> 12));
    int3 bm = BoxMin(c);
    int3 v = bm + ((sv - bm) & (N_ - 1));
    uint key = PackKey(v);
    float4 Lw = LdVox(gi);
    if (VKey.Load(gi * 4) != key) { Lw = 0; VKey.Store(gi * 4, key); }
    uint4 acc = Accum.Load4(gi * 16);
    if (acc.w > 0)
    {
        float3 smp = float3((float)acc.x, (float)acc.y, (float)acc.z) / (FP_ * (float)acc.w);
        float a = max(1.0 / (Lw.w + 1.0), ALPHA_MIN_);
        Lw.xyz = Lw.xyz + (smp - Lw.xyz) * a;
        Lw.w = min(Lw.w + 1.0, WMAX_);
        Accum.Store4(gi * 16, uint4(0, 0, 0, 0));
    }
    else if (Lw.w > 0 && !Coasting())
    {
        float vs = VS(c);
        float3 C = ((float3)v + 0.5) * vs;
        if (SeenFree(C, 0.8660254 * vs))
        {
            Lw.w = Lw.w * CARVE_DECAY_;
            if (Lw.w < CARVE_KILL_) Lw.w = 0;
        }
    }
    StVox(gi, Lw);
}

// ---- pass C: brick occupancy / known
[numthreads(64, 1, 1)]
void CSOccupancy(uint3 id : SV_DispatchThreadID)
{
    LoadCam();
    uint gi = id.x;
    if (gi >= NC_ * NB3_) return;
    int c = (int)(gi / NB3_); uint b = gi - (uint)c * NB3_;
    int3 bs = int3((int)(b & 15), (int)((b >> 4) & 15), (int)(b >> 8));
    uint occ = 0;
    for (int k = 0; k < 64; k++)
    {
        int3 o = int3(k & 3, (k >> 2) & 3, k >> 4);
        int3 s = bs * 4 + o;
        uint si = (uint)c * N3_ + (uint)((s.z * N_ + s.y) * N_ + s.x);
        if (LdVox(si).w > 0) occ = 1;
    }
    int3 bmb = BoxMin(c) >> 2;
    int3 wb = bmb + ((bs - bmb) & (NB_ - 1));
    uint key = PackKey(wb);
    uint4 st = Brick.Load4(gi * 16);
    if (st.z != key) { st.y = 0; st.z = key; }
    float vs = VS(c);
    float3 C = ((float3)wb * 4.0 + 2.0) * vs;
    bool fr = SeenFree(C, (0.8660254 * 4.0) * vs);
    if (occ != 0 || fr) st.y = 1;
    st.x = occ;
    Brick.Store4(gi * 16, st);
}

// ---- pass D: trace (8 cosine rays per 1/8-res probe)
uint Pcg(uint v)
{
    uint s = v * 747796405u + 2891336453u;
    uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
float U01(uint h) { return (float)(h >> 8) * (1.0 / 16777216.0); }
float Vdc(uint b) { return (float)(reversebits(b) >> 8) * (1.0 / 16777216.0); }
int3 CellOf(float3 p, int c) { return (int3)floor(p / VS(c)); }
float ExitT(float3 O, float3 d, float3 inv, float3 cmin, float size)
{
    float3 fa = float3(d.x > 0 ? cmin.x + size : cmin.x, d.y > 0 ? cmin.y + size : cmin.y, d.z > 0 ? cmin.z + size : cmin.z);
    float3 tv = (fa - O) * inv;
    tv = float3(d.x != 0 ? tv.x : INF_, d.y != 0 ? tv.y : INF_, d.z != 0 ? tv.z : INF_);
    return min(tv.x, min(tv.y, tv.z));
}
// [R26 vox9] ch8 helper: normal of the hit voxel from the occupancy of its 6 neighbours (same cascade), facing = max(0, dot(n, -d))
bool OccAt(int c, int3 v) { return InBox(c, v) && LdVox(SlotIndex(c, v)).w > 0; }
float VoxFacing(int c, int3 v, float3 d)
{
    float3 nv = float3((OccAt(c, v - int3(1, 0, 0)) ? 1.0 : 0.0) - (OccAt(c, v + int3(1, 0, 0)) ? 1.0 : 0.0),
                       (OccAt(c, v - int3(0, 1, 0)) ? 1.0 : 0.0) - (OccAt(c, v + int3(0, 1, 0)) ? 1.0 : 0.0),
                       (OccAt(c, v - int3(0, 0, 1)) ? 1.0 : 0.0) - (OccAt(c, v + int3(0, 0, 1)) ? 1.0 : 0.0));
    float ln = sqrt(dot(nv, nv));
    return ln > 0 ? clamp(dot(nv, -d) / max(ln, 1e-6), 0.0, 1.0) : 1.0;
}
bool Trace(float3 O, float3 d, out float3 L, out float th, out float fac)
{
    L = 0; th = TMAX_; fac = 0;
    float3 inv = float3(d.x != 0 ? 1.0 / d.x : INF_, d.y != 0 ? 1.0 / d.y : INF_, d.z != 0 ? 1.0 / d.z : INF_);
    float t = 0;
    [loop] for (int s = 0; s < MAX_STEPS_; s++)
    {
        float3 p = O + d * t;
        if (t > TMAX_) return false;
        int cf = -1; int3 Vf = 0;
        [loop] for (int c = 0; c < NC_; c++)
        {
            int3 v = CellOf(p, c);
            if (InBox(c, v)) { cf = c; Vf = v; break; }
        }
        if (cf < 0) return false;
        int dc = cf; bool vox = false; int3 Vd = Vf;
        [loop] for (int c2 = cf; c2 < NC_; c2++)
        {
            int3 v2 = CellOf(p, c2);
            if (!InBox(c2, v2)) continue;
            uint2 br = Brick.Load2(BrickIndex(c2, v2) * 16);
            if (br.x != 0)
            {
                float4 Lw = LdVox(SlotIndex(c2, v2));
                if (Lw.w > 0) { L = Lw.xyz; th = t; fac = VoxFacing(c2, v2, d); return true; }
                dc = c2; vox = true; Vd = v2; break;
            }
            if (br.y != 0) { dc = c2; vox = false; Vd = v2; break; }
        }
        float vsd = VS(dc);
        int3 cmi = vox ? Vd : (Vd >> 2) * 4;
        float tt = ExitT(O, d, inv, (float3)cmi * vsd, vox ? vsd : 4.0 * vsd);
        if (dc > cf)
        {
            float vsf = VS(cf);
            tt = min(tt, ExitT(O, d, inv, (float3)((Vf >> 2) * 4) * vsf, 4.0 * vsf));
        }
        t = tt + EPS_;
    }
    return false;
}
// ======================================================================================================
// [gauss] Gaussian offscreen memory (OffscreenMemory=Gauss). Replaces the dense 3x64^3 voxel cascades by a
// budgeted set of oriented surface disks ("2D Gaussians") kept in a bucketed hash table; produces the SAME
// 9 probe channels through the shared CSTrace / CSTemporal0 / CSFilter passes. Pose, median, reset rules
// (Fresh(), Coasting(), vox_stab.h) are shared with the voxel path.
//   key   : 1 occupied | lvl 3b (cell 0.025*2^lvl) | normal bucket 3b (dominant +-axis) | cell xyz 8b each (toroidal)
//   table : GNBKT_ buckets x GSLOTS_ slots, insert = read-scan for the key, then in-order CAS into empty slots
//   accum : per slot 16 uints (pos offset in cell 1/1024, n*1024, rgb*4096, su,sv in cell/256, count, anchor cell xyz)
//   params: per slot 4 float4 (pos,w) (n,su) (u,sv) (rgb,lastSeen); disk = ellipse 1.5 sigma, su along u (view-tangent)
//   grid  : per frame linked lists over the voxel cascade cells (heads in VKey, bricks in Brick.x, nodes in GMisc)
//   budget: w-histogram of survivors -> threshold; slots not observed this frame with w < threshold are dropped
// Buffers in Gauss mode: u4 GAcc (=Accum slot), u5 GPar (=Vox slot), u6 heads (VKey), u7 bricks, u14 GMisc (=Dbg slot)
// ======================================================================================================
#define GNBKT_   32768u
#define GSLOTS_  8u
#define GCAP_    262144u
#define GNODECAP_ 1048576u
#define GCNT_    (GCAP_ + 2u * GNODECAP_)      // counters (uint index into GMisc)
#define GC_LIVE_ 0u
#define GC_NODES_ 1u
#define GC_THR_  2u
#define GC_OVF_  3u
#define GC_LIVELAST_ 4u
#define GC_NEW_  5u
#define GC_HIST_ 16u                           // 64 bins of floor(w)
#define GREC_    (GCNT_ + 128u)                // per-slot 32 B trace record (pos, oct n, oct u, su, sv), written by CSGGridInsert
#define GLVL0_   0.025
#define GREFH4_  90u
#define GNLVL_   6
#define GRANGE_  12.8
#define GSIG_    0.8
#define GDISK_   1.5
#ifndef GLISTMAX_
#define GLISTMAX_ 128
#endif
#ifndef GMAXSTEPS_
#define GMAXSTEPS_ 160
#endif
#define GAXMAX_  8
#define GEMPTY_  0xffffffffu
#define GAcc  Accum
#define GPar  Vox
#define GHead VKey
#define GMisc Dbg
uint  GBudget() { return ZeroCount & 0x3fffffu; }
float GCosMin() { return max((float)(ZeroCount >> 22) / 1023.0, 0.05); }
float GCs(uint lvl) { return GLVL0_ * (float)(1u << lvl); }
uint  GHash(uint key) { return Pcg(key) & (GNBKT_ - 1u); }
uint  NBucket(float3 n)
{
    float3 a = abs(n);
    if (a.x >= a.y && a.x >= a.z) return n.x >= 0 ? 0u : 1u;
    if (a.y >= a.z) return n.y >= 0 ? 2u : 3u;
    return n.z >= 0 ? 4u : 5u;
}
uint   OctEnc(float3 n)
{
    n /= (abs(n.x) + abs(n.y) + abs(n.z));
    float2 e = n.z >= 0 ? n.xy : (1.0 - abs(n.yx)) * float2(n.x >= 0 ? 1.0 : -1.0, n.y >= 0 ? 1.0 : -1.0);
    uint2 q = (uint2)round(saturate(e * 0.5 + 0.5) * 65535.0);
    return q.x | (q.y << 16);
}
float3 OctDec(uint p)
{
    float2 e = float2((float)(p & 0xffffu), (float)(p >> 16)) / 65535.0 * 2.0 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x += n.x >= 0 ? -t : t; n.y += n.y >= 0 ? -t : t;
    return normalize(n);
}
float3 TangentU(float3 n, float3 v)
{
    float3 t = v - n * dot(v, n);
    float l = length(t);
    if (l > 1e-4) return t / l;
    float3 a = abs(n.x) < 0.9 ? float3(1, 0, 0) : float3(0, 1, 0);
    return normalize(cross(n, a));
}
// ---- clear (fresh state)
[numthreads(64, 1, 1)]
void CSGClear(uint3 id : SV_DispatchThreadID)
{
    if (!Fresh()) return;
    uint i = id.x;
    if (i < GCAP_)
    {
        GMisc.Store(i * 4, 0u);
        [unroll] for (uint k = 0; k < 4; k++) { GAcc.Store4(i * 64 + k * 16, uint4(0, 0, 0, 0)); GPar.Store4(i * 64 + k * 16, uint4(0, 0, 0, 0)); }
    }
    if (i < 128) GMisc.Store((GCNT_ + i) * 4, 0u);
}
// ---- insert this frame's 1/4-res samples (one per Pos4 texel)
[numthreads(8, 8, 1)]
void CSGInsert(uint3 id : SV_DispatchThreadID)
{
    LoadCam();
    if (id.x >= W4 || id.y >= H4 || Coasting()) return;
    uint o = id.y * W4 + id.x;
    float4 P = Ld4(Pos4, o);
    if (!(P.w > 0)) return;
    float3 n = Ld4(Nrm4, o).xyz;
    float3 v = CamPos - P.xyz; float dist = length(v); v /= max(dist, 1e-6);
    if (dist > GRANGE_) return;                                          // background / far: not kept
    float sp = P.w * 2.0 * Th / (float)min(H4, GREFH4_);                 // 1/4-res texel footprint (m), capped at the 640x360 training grid -> disk count independent of the internal resolution
    uint lvl = (uint)clamp((int)floor(log2(max(sp, 1e-6) / GLVL0_) + 0.5), 0, GNLVL_ - 1);
    float cs = GCs(lvl);
    float base = GSIG_ * max(sp, cs);
    float cosi = clamp(abs(dot(v, n)), GCosMin(), 1.0);
    int3 cell = (int3)floor(P.xyz / cs);
    uint key = 0x80000000u | (lvl << 27) | (NBucket(n) << 24) | ((uint)(cell.x & 255) << 16) | ((uint)(cell.y & 255) << 8) | (uint)(cell.z & 255);
    uint b = GHash(key) * GSLOTS_, slot = GEMPTY_;
    [loop] for (uint s = 0; s < GSLOTS_; s++) if (GMisc.Load((b + s) * 4) == key) { slot = b + s; break; }
    if (slot == GEMPTY_)
    {
        [loop] for (uint s2 = 0; s2 < GSLOTS_; s2++)
        {
            uint prev;
            GMisc.InterlockedCompareExchange((b + s2) * 4, 0u, key, prev);
            if (prev == 0u) { slot = b + s2; GMisc.InterlockedAdd((GCNT_ + GC_NEW_) * 4, 1u); break; }
            if (prev == key) { slot = b + s2; break; }
        }
    }
    if (slot == GEMPTY_) { GMisc.InterlockedAdd((GCNT_ + GC_OVF_) * 4, 1u); return; }
    float3 off = saturate(P.xyz / cs - (float3)cell);
    uint3 qo = (uint3)floor(off * 1023.0 + 0.5);
    int3 qn = (int3)round(n * 1024.0);
    uint3 qc = Quant(BlockColor((int)id.x, (int)id.y, P.w));
    uint qu = (uint)min(floor(base / cosi / cs * 256.0 + 0.5), 65535.0), qv = (uint)min(floor(base / cs * 256.0 + 0.5), 65535.0);
    uint a = slot * 64;
    GAcc.InterlockedAdd(a + 0, qo.x); GAcc.InterlockedAdd(a + 4, qo.y); GAcc.InterlockedAdd(a + 8, qo.z);
    GAcc.InterlockedAdd(a + 12, asuint(qn.x)); GAcc.InterlockedAdd(a + 16, asuint(qn.y)); GAcc.InterlockedAdd(a + 20, asuint(qn.z));
    GAcc.InterlockedAdd(a + 24, qc.x); GAcc.InterlockedAdd(a + 28, qc.y); GAcc.InterlockedAdd(a + 32, qc.z);
    GAcc.InterlockedAdd(a + 36, qu); GAcc.InterlockedAdd(a + 40, qv); GAcc.InterlockedAdd(a + 44, 1u);
    GAcc.Store3(a + 48, asuint(cell));                                   // anchor (same for all samples of this key)
}
// ---- resolve: EMA of this frame's samples, carving, range prune, budget drop, survivor histogram
[numthreads(64, 1, 1)]
void CSGResolve(uint3 id : SV_DispatchThreadID)
{
    LoadCam();
    uint i = id.x;
    if (i >= GCAP_) return;
    uint key = GMisc.Load(i * 4);
    if (key == 0u) return;
    uint a = i * 64;
    uint4 A0 = GAcc.Load4(a), A1 = GAcc.Load4(a + 16), A2 = GAcc.Load4(a + 32), A3 = GAcc.Load4(a + 48);
    float4 p0 = Ld4(GPar, i * 4 + 0), p1 = Ld4(GPar, i * 4 + 1), p2 = Ld4(GPar, i * 4 + 2), p3 = Ld4(GPar, i * 4 + 3);
    uint cnt = A2.w;
    float cs = GCs((key >> 27) & 7u);
    bool kill = false;
    if (cnt > 0)
    {
        float ic = 1.0 / (float)cnt;
        float3 sP = ((float3)asint(A3.xyz) + float3((float)A0.x, (float)A0.y, (float)A0.z) * (ic / 1023.0)) * cs;
        float3 sN = float3((float)asint(A0.w), (float)asint(A1.x), (float)asint(A1.y)) * ic;
        sN = sN / max(length(sN), 1e-6);
        float3 sC = float3((float)A1.z, (float)A1.w, (float)A2.x) * (ic / FP_);
        float sU = (float)A2.y * ic / 256.0 * cs, sV = (float)A2.z * ic / 256.0 * cs;
        if (p0.w <= 0) { p0 = float4(sP, 1.0); p1 = float4(sN, sU); p2.w = sV; p3.xyz = sC; }
        else
        {
            float al = max(1.0 / (p0.w + 1.0), ALPHA_MIN_);
            p0.xyz += (sP - p0.xyz) * al;
            float3 nn = p1.xyz + (sN - p1.xyz) * al; p1.xyz = nn / max(length(nn), 1e-6);
            p1.w += (sU - p1.w) * al; p2.w += (sV - p2.w) * al;
            p3.xyz += (sC - p3.xyz) * al;
            p0.w = min(p0.w + 1.0, WMAX_);
        }
        p2.xyz = TangentU(p1.xyz, normalize(CamPos - p0.xyz));
        p3.w = (float)FrameIdx;
        GAcc.Store4(a, uint4(0, 0, 0, 0)); GAcc.Store4(a + 16, uint4(0, 0, 0, 0)); GAcc.Store4(a + 32, uint4(0, 0, 0, 0));
    }
    else if (p0.w > 0 && !Coasting())
    {
        if (SeenFree(p0.xyz, GDISK_ * max(p1.w, p2.w)))
        {
            p0.w *= CARVE_DECAY_;
            if (p0.w < CARVE_KILL_) kill = true;
        }
    }
    float3 dd = abs(p0.xyz - CamPos);
    if (max(dd.x, max(dd.y, dd.z)) > GRANGE_) kill = true;
    if (cnt == 0 && p0.w < asfloat(GMisc.Load((GCNT_ + GC_THR_) * 4))) kill = true;
    if (p0.w <= 0) kill = true;
    if (kill)
    {
        GMisc.Store(i * 4, 0u);
        GPar.Store4(i * 64, uint4(0, 0, 0, 0));
        return;
    }
    St4(GPar, i * 4 + 0, p0); St4(GPar, i * 4 + 1, p1); St4(GPar, i * 4 + 2, p2); St4(GPar, i * 4 + 3, p3);
    GMisc.InterlockedAdd((GCNT_ + GC_LIVE_) * 4, 1u);
    GMisc.InterlockedAdd((GCNT_ + GC_HIST_ + (uint)clamp((int)p0.w, 0, 63)) * 4, 1u);
}
// ---- budget: threshold for the next frame from the survivor histogram (1 thread)
[numthreads(1, 1, 1)]
void CSGBudget(uint3 id : SV_DispatchThreadID)
{
    uint budget = GBudget(), live = GMisc.Load((GCNT_ + GC_LIVE_) * 4);
    float thr = 0;
    if (budget > 0 && live > budget)
    {
        uint cum = 0;
        [loop] for (int b = 63; b >= 0; b--)
        {
            uint h = GMisc.Load((GCNT_ + GC_HIST_ + (uint)b) * 4);
            if (cum + h > budget) { thr = (float)(b + 1); break; }
            cum += h;
        }
    }
    GMisc.Store((GCNT_ + GC_THR_) * 4, asuint(thr));
    GMisc.Store((GCNT_ + GC_LIVELAST_) * 4, live);
    GMisc.Store((GCNT_ + GC_LIVE_) * 4, 0u);
    GMisc.Store((GCNT_ + GC_NODES_) * 4, 0u);
    [loop] for (uint k = 0; k < 64; k++) GMisc.Store((GCNT_ + GC_HIST_ + k) * 4, 0u);
}
// ---- grid: clear heads + brick flags, then link every live disk into the cells its bounding box touches near its plane
[numthreads(64, 1, 1)]
void CSGGridClear(uint3 id : SV_DispatchThreadID)
{
    uint gi = id.x;
    if (gi < NC_ * N3_) GHead.Store(gi * 4, GEMPTY_);
    if (gi < NC_ * NB3_) Brick.Store4(gi * 16, uint4(0, 0, 0, 0));
}
[numthreads(64, 1, 1)]
void CSGGridInsert(uint3 id : SV_DispatchThreadID)
{
    LoadCam();
    uint i = id.x;
    if (i >= GCAP_ || GMisc.Load(i * 4) == 0u) return;
    float4 p0 = Ld4(GPar, i * 4 + 0), p1 = Ld4(GPar, i * 4 + 1), p2 = Ld4(GPar, i * 4 + 2);
    float r = GDISK_ * max(p1.w, p2.w);
    int c = 0;   // finest cascade with r <= cell size that contains the disk centre (else coarser)
    [loop] while (c < NC_ - 1 && (r > VS(c) || !InBox(c, CellOf(p0.xyz, c)))) c++;
    GMisc.Store4((GREC_ + i * 8) * 4, uint4(asuint(p0.xyz), OctEnc(p1.xyz)));
    GMisc.Store4((GREC_ + i * 8 + 4) * 4, uint4(OctEnc(p2.xyz), asuint(p1.w), asuint(p2.w), 0u));
    float vs = VS(c);
    int3 lo = (int3)floor((p0.xyz - r) / vs), hi = (int3)floor((p0.xyz + r) / vs);
    int3 ctr = (int3)floor(p0.xyz / vs);
    lo = max(lo, ctr - GAXMAX_ / 2); hi = min(hi, ctr + GAXMAX_ / 2);
    float tol = 0.8660254 * vs, rr = r + tol;
    [loop] for (int z = lo.z; z <= hi.z; z++)
    [loop] for (int y = lo.y; y <= hi.y; y++)
    [loop] for (int x = lo.x; x <= hi.x; x++)
    {
        int3 v = int3(x, y, z);
        if (!InBox(c, v)) continue;
        float3 cc = ((float3)v + 0.5) * vs - p0.xyz;
        if (abs(dot(cc, p1.xyz)) > tol || dot(cc, cc) > rr * rr) continue;
        uint node;
        GMisc.InterlockedAdd((GCNT_ + GC_NODES_) * 4, 1u, node);
        if (node >= GNODECAP_) return;
        uint prev;
        GHead.InterlockedExchange(SlotIndex(c, v) * 4, node, prev);
        GMisc.Store2((GCAP_ + node * 2) * 4, uint2(i, prev));
        Brick.Store(BrickIndex(c, v) * 16, 1u);
    }
}
// ---- trace one ray against the disks (nearest hit; same outputs as Trace)
bool GHitList(uint head, float3 O, float3 d, inout float best, inout uint bi)
{
    uint nd = head;
    [loop] for (int k = 0; k < GLISTMAX_ && nd != GEMPTY_; k++)
    {
        uint2 e = GMisc.Load2((GCAP_ + nd * 2) * 4);
        nd = e.y;
        uint4 r0 = GMisc.Load4((GREC_ + e.x * 8) * 4);
        float3 gp = asfloat(r0.xyz), gn = OctDec(r0.w);
        float den = dot(d, gn);
        if (abs(den) < 1e-4) continue;
        float t = dot(gp - O, gn) / den;
        if (!(t > 0.0) || t >= best) continue;
        uint4 r1 = GMisc.Load4((GREC_ + e.x * 8 + 4) * 4);
        float3 gu = OctDec(r1.x);
        float3 X = O + d * t - gp;
        float au = dot(X, gu) / max(asfloat(r1.y), 1e-6), av = dot(X, cross(gn, gu)) / max(asfloat(r1.z), 1e-6);
        if (au * au + av * av <= GDISK_ * GDISK_) { best = t; bi = e.x; }
    }
    return bi != GEMPTY_;
}
bool GTrace(float3 O, float3 d, out float3 L, out float th, out float fac)
{
    L = 0; th = TMAX_; fac = 0;
    float3 inv = float3(d.x != 0 ? 1.0 / d.x : INF_, d.y != 0 ? 1.0 / d.y : INF_, d.z != 0 ? 1.0 / d.z : INF_);
    float t = 0, best = TMAX_; uint bi = GEMPTY_;
    uint last0 = GEMPTY_, last1 = GEMPTY_, last2 = GEMPTY_;   // lists already tested (the ray is still inside that cell)
    [loop] for (int s = 0; s < GMAXSTEPS_; s++)
    {
        if (t > TMAX_ || t >= best) break;
        float3 p = O + d * t;
        int cf = -1;
        [loop] for (int c = 0; c < NC_; c++) if (InBox(c, CellOf(p, c))) { cf = c; break; }
        if (cf < 0) break;
        float tt = INF_;
        [loop] for (int c2 = cf; c2 < NC_; c2++)
        {
            int3 v = CellOf(p, c2);
            if (!InBox(c2, v)) continue;
            float vs = VS(c2);
            if (Brick.Load(BrickIndex(c2, v) * 16) == 0u) { tt = min(tt, ExitT(O, d, inv, (float3)((v >> 2) * 4) * vs, 4.0 * vs)); continue; }
            uint si = SlotIndex(c2, v);
            bool seen = (c2 == 0 && last0 == si) || (c2 == 1 && last1 == si) || (c2 == 2 && last2 == si);
            if (!seen)
            {
                if (c2 == 0) last0 = si; else if (c2 == 1) last1 = si; else last2 = si;
                uint hd = GHead.Load(si * 4);
                if (hd != GEMPTY_) GHitList(hd, O, d, best, bi);
            }
            tt = min(tt, ExitT(O, d, inv, (float3)v * vs, vs));
        }
        t = tt + EPS_;
    }
    if (bi == GEMPTY_ || best >= TMAX_) return false;
    L = Ld4(GPar, bi * 4 + 3).xyz; th = best;
    fac = clamp(dot(Ld4(GPar, bi * 4 + 1).xyz, -d), 0.0, 1.0);
    return true;
}

[numthreads(8, 8, 1)]
void CSTrace(uint3 id : SV_DispatchThreadID)
{
    LoadCam();
    if (id.x >= W8 || id.y >= H8) return;
    uint pix = id.y * W8 + id.x;
    uint q = (id.y * 2 + 1) * W4 + id.x * 2 + 1;
    float4 P = Ld4(Pos4, q); float3 n = Ld4(Nrm4, q).xyz;
    bool valid = P.w > 0;
    float3 Es = 0, Ds = 0; float hits = 0, hdS = 0, faS = 0;
    if (valid)
    {
        uint h1 = Pcg(pix ^ Pcg(FrameIdx * 2 + 1)); uint h2 = Pcg(h1);
        float cp1 = U01(h1), cp2 = U01(h2);
        float sgn = n.z >= 0 ? 1.0 : -1.0;
        float aa = -1.0 / (sgn + n.z); float bb = n.x * n.y * aa;
        float3 tg = float3(1.0 + sgn * n.x * n.x * aa, sgn * bb, -sgn * n.x);
        float3 bi = float3(bb, sgn + n.y * n.y * aa, -n.y);
        [loop] for (uint k = 0; k < RRays; k++)
        {
            float u1 = ((float)k + 0.5) / (float)RRays + cp1; u1 = u1 - floor(u1);
            float u2 = Vdc(k) + cp2; u2 = u2 - floor(u2);
            float r = sqrt(u1), phi = 2.0 * PI_ * u2;
            float lx = r * cos(phi), ly = r * sin(phi), lz = sqrt(max(0.0, 1.0 - u1));
            float3 d = lx * tg + ly * bi + lz * n;
            float3 O = P.xyz + n * VS0_ + d * VS0_;
            float3 L; float th, fc;
            if (((Flags & GAUSS_FLAG_) ? GTrace(O, d, L, th, fc) : Trace(O, d, L, th, fc))) { Es += L; Ds += d * Lum(L); hits += 1.0; hdS += th / TMAX_; faS += fc; } else hdS += 1.0;
        }
    }
    float3 E = PI_ * Es / (float)RRays;
    St4(Probe, pix * 3 + 0, float4(E, hits / (float)RRays));
    St4(Probe, pix * 3 + 1, float4(Ds, valid ? 1.0 : 0.0));
    St4(Probe, pix * 3 + 2, float4(valid ? hdS / (float)RRays : 0.0, hits > 0 ? faS / hits : 0.0, 0, 0));   // [R26 vox9] ch7 mean hit dist, ch8 facing
}


// ---- [gauss] trace, one thread per ray (8 probes x 8 rays per group, groupshared reduction): same rays/outputs as CSTrace
groupshared float gsG[64 * 9];
[numthreads(64, 1, 1)]
void CSGTrace(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    LoadCam();
    uint pix = gid.x * 8 + (gi >> 3), k = gi & 7u;
    bool inR = pix < W8 * H8;
    uint py = inR ? pix / W8 : 0, px = inR ? pix - py * W8 : 0;
    uint q = (py * 2 + 1) * W4 + px * 2 + 1;
    float4 P = Ld4(Pos4, q); float3 n = Ld4(Nrm4, q).xyz;
    bool valid = inR && P.w > 0 && k < RRays;
    float3 E = 0, Dl = 0; float hit = 0, hd = 1.0, fa = 0;
    if (valid)
    {
        uint h1 = Pcg(pix ^ Pcg(FrameIdx * 2 + 1)); uint h2 = Pcg(h1);
        float cp1 = U01(h1), cp2 = U01(h2);
        float sgn = n.z >= 0 ? 1.0 : -1.0;
        float aa = -1.0 / (sgn + n.z); float bb = n.x * n.y * aa;
        float3 tg = float3(1.0 + sgn * n.x * n.x * aa, sgn * bb, -sgn * n.x);
        float3 bi = float3(bb, sgn + n.y * n.y * aa, -n.y);
        float u1 = ((float)k + 0.5) / (float)RRays + cp1; u1 = u1 - floor(u1);
        float u2 = Vdc(k) + cp2; u2 = u2 - floor(u2);
        float r = sqrt(u1), phi = 2.0 * PI_ * u2;
        float3 d = r * cos(phi) * tg + r * sin(phi) * bi + sqrt(max(0.0, 1.0 - u1)) * n;
        float3 O = P.xyz + n * VS0_ + d * VS0_;
        float3 L; float th, fc;
        if (GTrace(O, d, L, th, fc)) { E = L; Dl = d * Lum(L); hit = 1.0; hd = th / TMAX_; fa = fc; }
    }
    uint b = gi * 9;
    gsG[b + 0] = E.x; gsG[b + 1] = E.y; gsG[b + 2] = E.z; gsG[b + 3] = Dl.x; gsG[b + 4] = Dl.y; gsG[b + 5] = Dl.z;
    gsG[b + 6] = hit; gsG[b + 7] = hd; gsG[b + 8] = fa;
    GroupMemoryBarrierWithGroupSync();
    if (k != 0 || !inR) return;
    float3 Es = 0, Ds = 0; float hits = 0, hdS = 0, faS = 0;
    [unroll] for (uint j = 0; j < 8; j++)
    {
        uint c = (gi + j) * 9;
        Es += float3(gsG[c], gsG[c + 1], gsG[c + 2]); Ds += float3(gsG[c + 3], gsG[c + 4], gsG[c + 5]);
        hits += gsG[c + 6]; hdS += gsG[c + 7]; faS += gsG[c + 8];
    }
    bool pv = P.w > 0;
    float3 Eo = PI_ * Es / (float)RRays;
    St4(Probe, pix * 3 + 0, float4(Eo, hits / (float)RRays));
    St4(Probe, pix * 3 + 1, float4(Ds, pv ? 1.0 : 0.0));
    St4(Probe, pix * 3 + 2, float4(pv ? hdS / (float)RRays : 0.0, hits > 0 ? faS / hits : 0.0, 0, 0));
}

// ---- pass E: output of the temporal pass with no history (first frame of a fresh state)
[numthreads(8, 8, 1)]
void CSTemporal0(uint3 id : SV_DispatchThreadID)
{
    LoadCam();
    if (id.x >= W8 || id.y >= H8) return;
    uint pix = id.y * W8 + id.x;
    uint q = (id.y * 2 + 1) * W4 + id.x * 2 + 1;
    bool valid = Ld4(Pos4, q).w > 0;
    float4 fE = Ld4(Probe, pix * 3 + 0); float4 fD = Ld4(Probe, pix * 3 + 1); float4 fX = Ld4(Probe, pix * 3 + 2);
    float3 E = fE.xyz, D = fD.xyz; float C = fE.w;
    if (!valid) { E = 0; D = 0; C = 0; }
    float3 Dv = float3(dot(D, CamRight), dot(D, CamUp), dot(D, CamFwd));
    float ln = sqrt(Dv.x * Dv.x + Dv.y * Dv.y + Dv.z * Dv.z);
    Dv = ln > 1e-6 ? Dv / max(ln, 1e-6) : 0;
    uint o = pix * 9 * 4;
    FSrc.Store3(o, asuint(E)); FSrc.Store3(o + 12, asuint(Dv)); FSrc.Store(o + 24, asuint(C));
    FSrc.Store2(o + 28, asuint(valid ? fX.xy : float2(0, 0)));
}

// ---- pass F: one a-trous iteration FSrc -> FDst (last iteration: renormalise D, zero invalid, fp16 round, NCHW)
float4 ProbeP(int x, int y) { return Ld4(Pos4, (uint)((y * 2 + 1) * (int)W4 + x * 2 + 1)); }
float3 ProbeN(int x, int y) { return Ld4(Nrm4, (uint)((y * 2 + 1) * (int)W4 + x * 2 + 1)).xyz; }
void LdOut(uint pix, out float v[9]) { [unroll] for (int i = 0; i < 9; i++) v[i] = asfloat(FSrc.Load((pix * 9 + i) * 4)); }
[numthreads(8, 8, 1)]
void CSFilter(uint3 id : SV_DispatchThreadID)
{
    LoadCam();
    if (id.x >= W8 || id.y >= H8) return;
    int x = (int)id.x, y = (int)id.y; int s = (int)FiltStep;
    float4 P = ProbeP(x, y); float3 n = ProbeN(x, y); bool valid = P.w > 0;
    const float kw[3] = { 0.25, 0.5, 0.25 };
    float acc[9] = { 0, 0, 0, 0, 0, 0, 0, 0, 0 }; float sw = 0;
    [unroll] for (int j = 0; j < 3; j++)
        [unroll] for (int i = 0; i < 3; i++)
        {
            int yy = clamp(y + (j - 1) * s, 0, (int)H8 - 1), xx = clamp(x + (i - 1) * s, 0, (int)W8 - 1);
            float4 Pq = ProbeP(xx, yy); float3 nq = ProbeN(xx, yy);
            float dist = abs(dot(Pq.xyz - P.xyz, n));
            float tau = 0.05 + 0.01 * P.w;
            float r = dist / tau;
            float wg = exp(-(r * r));
            float wn = max(0.0, dot(nq, n)); wn = wn * wn; wn = wn * wn; wn = wn * wn;
            float w = kw[j] * kw[i] * wg * wn * (Pq.w > 0 ? 1.0 : 0.0);
            float cq[9]; LdOut((uint)(yy * (int)W8 + xx), cq);
            [unroll] for (int k = 0; k < 9; k++) acc[k] += cq[k] * w;
            sw += w;
        }
    float cur[9]; LdOut((uint)(y * (int)W8 + x), cur);
    float o[9];
    [unroll] for (int k = 0; k < 9; k++) o[k] = sw > 1e-6 ? acc[k] / max(sw, 1e-6) : cur[k];
    uint pix = (uint)(y * (int)W8 + x);
    if (FiltLast != 0)
    {
        float ln = sqrt(o[3] * o[3] + o[4] * o[4] + o[5] * o[5]);
        float3 D = ln > 1e-6 ? float3(o[3], o[4], o[5]) / max(ln, 1e-6) : 0;
        o[3] = D.x; o[4] = D.y; o[5] = D.z;
        if (HdrMode()) { o[0] = log(1.0 + max(o[0], 0.0)); o[1] = log(1.0 + max(o[1], 0.0)); o[2] = log(1.0 + max(o[2], 0.0)); }   // [hdrvox]
        if (!valid) { [unroll] for (int k2 = 0; k2 < 9; k2++) o[k2] = 0; }
        // [vox_glow_fix] Soft luminance knee/clamp at 1.5 on decoded linear E = expm1(clamp(E, 0, 5))
        {
            float3 ec = clamp(float3(o[0], o[1], o[2]), 0.0, 5.0);
            float3 lin = max(exp(ec) - 1.0, 0.0);
            float lum = 0.2126 * lin.x + 0.7152 * lin.y + 0.0722 * lin.z;
            float scale = (lum > 1e-6) ? ((1.5 * tanh(min(lum / 1.5, 20.0))) / max(lum, 1e-6)) : 1.0;
            float3 lin2 = lin * scale;
            o[0] = log(1.0 + lin2.x); o[1] = log(1.0 + lin2.y); o[2] = log(1.0 + lin2.z);
        }
        if (FiltLast == 2u)
        {
            [unroll] for (int k5 = 0; k5 < 9; k5++) FDst.Store((pix * 9 + k5) * 4, asuint(o[k5]));
        }
        else
        {
            uint plane = W8 * H8;
            [unroll] for (int k4 = 0; k4 < 9; k4++) FDst.Store((k4 * plane + pix) * 4, asuint(f16tof32(f32tof16(o[k4]))));
        }
    }
    else
    {
        [unroll] for (int k3 = 0; k3 < 9; k3++) FDst.Store((pix * 9 + k3) * 4, asuint(o[k3]));
    }
}

// ---- pass G: [vox_glow_fix] 3x3 depth-aware probe filter on the 1/8 grid (FSrc NHWC -> FDst NCHW, fp16-rounded)
float ProbeZl(int x, int y)
{
    uint px = min((uint)(x * 8 + 4), W - 1u);
    uint py = min((uint)(y * 8 + 4), H - 1u);
    return ZlAt(py * W + px);
}
[numthreads(8, 8, 1)]
void CSPostFilter(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= W8 || id.y >= H8) return;
    int x = (int)id.x, y = (int)id.y;
    float zp = ProbeZl(x, y);
    float tau = 0.04 + 0.05 * abs(zp);
    float acc[9] = { 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    float sw = 0.0;
    [unroll] for (int dy = -1; dy <= 1; dy++)
        [unroll] for (int dx = -1; dx <= 1; dx++)
        {
            float spat = (dy == 0 && dx == 0) ? 1.0 : ((dy == 0 || dx == 0) ? 0.5 : 0.25);
            int yy = clamp(y + dy, 0, (int)H8 - 1);
            int xx = clamp(x + dx, 0, (int)W8 - 1);
            float zd = ProbeZl(xx, yy);
            float r = (zd - zp) / tau;
            float wd = exp(-(r * r));
            float ww = spat * wd;
            float cq[9]; LdOut((uint)(yy * (int)W8 + xx), cq);
            [unroll] for (int k = 0; k < 9; k++) acc[k] += cq[k] * ww;
            sw += ww;
        }
    uint pix = (uint)(y * (int)W8 + x);
    uint plane = W8 * H8;
    float invSw = 1.0 / max(sw, 1e-4);
    [unroll] for (int k4 = 0; k4 < 9; k4++)
        FDst.Store((k4 * plane + pix) * 4, asuint(f16tof32(f32tof16(acc[k4] * invSw))));
}

// ======================================================================================================
// [voxmem] persistent voxel memory: camera pose from depth + motion vectors (frame-to-frame rigid fit, Horn)
//   pass PoseAcc  : 1/4-res samples, current point Xc (this frame's depth) <-> previous point Xp (depth of the
//                   previous frame at the MV-reprojected pixel), per-group sums (n, sum Xc, sum Xp, sum Xc Xp^T, |X|^2)
//   pass PoseSolve: reduce, closed-form rotation (quaternion, power iteration on Horn's 4x4), translation, residual;
//                   chain onto the previous world pose. Bad fit / cut -> identity pose, valid = 0 (fresh state = the
//                   single-frame training recipe). Camera space = training camera (x right, y up, z forward), depth in
//                   median-normalised metres (median frozen at the last fresh frame), FOV = the game's.
// ======================================================================================================
#define NPS_ 23   // [voxstab] 18 pose sums + reprojected candidates, sum log z / count (cur), sum log z / count (prev, same pixel)
float4 RingAt(uint i) { return asfloat(HistRing.Load4(i * 16)); }
float  ZlFromG(float g) { return (exp2(g * LOG2_1001) - 1.0) / 1000.0; }
float3 CamPt(float px, float py, float z, float th)
{
    return float3((2.0 * (px + 0.5) / (float)W - 1.0) * th * Asp * z, (1.0 - 2.0 * (py + 0.5) / (float)H) * th * z, z);
}
groupshared float gsP[64 * NPS_];
[numthreads(8, 8, 1)]
void CSPoseAcc(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)
{
    float v[NPS_]; [unroll] for (int k = 0; k < NPS_; k++) v[k] = 0;
    float med = Median();
    if (id.x < W4 && id.y < H4 && med > 0)
    {
        uint px = id.x * 4 + 2, py = id.y * 4 + 2, i = py * W + px, n = W * H;
        uint cur = Slots & 0xff, prv = (Slots >> 8) & 0xff;
        float zlc = ZlAt(i);
        float2 mv = RingAt(cur * n + i).xy;
        float zlid = ZlFromG(RingAt(prv * n + i).z);   // [voxstab] previous frame, same pixel: depth statistics for cut detection
        if (ZlOk(zlc)) { v[19] = log(max(zlc, 1e-6)); v[20] = 1; }
        if (ZlOk(zlid)) { v[21] = log(max(zlid, 1e-6)); v[22] = 1; }
        float2 pp = float2((float)px, (float)py) + mv * float2((float)W, (float)H);
        int2 q = int2(floor(pp));   // bilinear previous depth (4 taps, rejected across depth edges)
        if (ZlOk(zlc) && all(q >= 0) && q.x + 1 < (int)W && q.y + 1 < (int)H)
        {
            float2 fq = pp - (float2)q; uint b0 = prv * n + (uint)q.y * W + (uint)q.x;
            float z00 = ZlFromG(RingAt(b0).z), z10 = ZlFromG(RingAt(b0 + 1).z), z01 = ZlFromG(RingAt(b0 + W).z), z11 = ZlFromG(RingAt(b0 + W + 1).z);
            float zmn = min(min(z00, z10), min(z01, z11)), zmx = max(max(z00, z10), max(z01, z11));
            float zlp = lerp(lerp(z00, z10, fq.x), lerp(z01, z11, fq.x), fq.y);
            if (zmx - zmn > 0.03 * zmn) zlp = 1.0;   // depth edge: no reliable correspondence
            float zc = zlc / med * 3.0, zp = zlp / med * 3.0;
            float th = asfloat(ThGameBits);
            float3 xc = CamPt((float)px, (float)py, zc, th), xp = CamPt(pp.x, pp.y, zp, th);
            // [voxstab] view z changes with rotation (cos of the angle), the ray length does not: gate on it for fast turns
            bool same = (Flags & 32) ? abs(length(xp) - length(xc)) <= 0.1 * length(xc) : abs(zp - zc) <= 0.1 * zc;
            v[18] = 1;   // [voxstab] reprojected inside the previous frame
            if (ZlOk(zlp) && same)
            {
                v[0] = 1; v[1] = xc.x; v[2] = xc.y; v[3] = xc.z; v[4] = xp.x; v[5] = xp.y; v[6] = xp.z;
                [unroll] for (int a = 0; a < 3; a++) [unroll] for (int b = 0; b < 3; b++) v[7 + a * 3 + b] = xc[a] * xp[b];
                v[16] = dot(xc, xc); v[17] = dot(xp, xp);
            }
        }
    }
    [unroll] for (int k2 = 0; k2 < NPS_; k2++) gsP[gi * NPS_ + k2] = v[k2];
    GroupMemoryBarrierWithGroupSync();
    [loop] for (uint s = 32; s > 0; s >>= 1)
    {
        if (gi < s) { [unroll] for (int k3 = 0; k3 < NPS_; k3++) gsP[gi * NPS_ + k3] += gsP[(gi + s) * NPS_ + k3]; }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0)
    {
        uint g = gid.y * ((W4 + 7) / 8) + gid.x;
        [unroll] for (int k4 = 0; k4 < NPS_; k4++) Parts.Store((g * NPS_ + k4) * 4, asuint(gsP[k4]));
    }
}
groupshared float gsS[256 * NPS_];
float3x3 QuatToM(float4 q)   // q = (w, x, y, z)
{
    float w = q.x, x = q.y, y = q.z, z = q.w;
    return float3x3(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y));
}
void PoseSt(uint k, float v) { Pose.Store(k * 4, asuint(v)); }
[numthreads(256, 1, 1)]
void CSPoseSolve(uint gi : SV_GroupIndex)
{
    uint ng = ((W4 + 7) / 8) * ((H4 + 7) / 8);
    float v[NPS_]; [unroll] for (int k = 0; k < NPS_; k++) v[k] = 0;
    for (uint g = gi; g < ng; g += 256) { [unroll] for (int k1 = 0; k1 < NPS_; k1++) v[k1] += asfloat(Parts.Load((g * NPS_ + k1) * 4)); }
    [unroll] for (int k2 = 0; k2 < NPS_; k2++) gsS[gi * NPS_ + k2] = v[k2];
    GroupMemoryBarrierWithGroupSync();
    [loop] for (uint s = 128; s > 0; s >>= 1)
    {
        if (gi < s) { [unroll] for (int k3 = 0; k3 < NPS_; k3++) gsS[gi * NPS_ + k3] += gsS[(gi + s) * NPS_ + k3]; }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi != 0) return;
    float S[NPS_]; [unroll] for (int k4 = 0; k4 < NPS_; k4++) S[k4] = gsS[k4];
    Pose.Store(24 * 4, asuint(Median()));   // frozen depth median (diagnostics)
    float n = S[0];
    // [voxstab] hysteresis: a failed fit keeps the memory and coasts on the last velocity (no voxel writes) until
    // failStreak consecutive non-fitted frames; hard cut from the CPU or a detected cut (scene changed AND fit disagrees) resets.
    bool cut = (Flags & 2) != 0, nofit = (Flags & 16) != 0, hasPrev = PoseF(PO_HASPREV) > 0.5;
    uint streakMax = max(Misc & 15u, 1u), gapX = (Misc >> 4) & 15u;
    float cutRatio = (float)((Misc >> 8) & 255u) / 255.0, cutDepth = (float)((Misc >> 16) & 255u) / 100.0, cutRel = (float)((Misc >> 24) & 255u) / 100.0;
    float rel = 1e9; float3x3 R = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1); float3 t = 0; float ang = 0; float4 q = float4(1, 0, 0, 0);
    if (!nofit && n >= 64)
    {
        float3 mc = float3(S[1], S[2], S[3]) / n, mp = float3(S[4], S[5], S[6]) / n;
        float M[3][3];   // M[a][b] = sum (xc_a - mc_a)(xp_b - mp_b)
        [unroll] for (int a = 0; a < 3; a++) [unroll] for (int b = 0; b < 3; b++) M[a][b] = S[7 + a * 3 + b] - n * mc[a] * mp[b];
        float Sxx = M[0][0], Sxy = M[0][1], Sxz = M[0][2], Syx = M[1][0], Syy = M[1][1], Syz = M[1][2], Szx = M[2][0], Szy = M[2][1], Szz = M[2][2];
        float4x4 N = float4x4(Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx,
                              Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz,
                              Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy,
                              Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz);
        float sh = 0; [unroll] for (int r = 0; r < 4; r++) [unroll] for (int c2 = 0; c2 < 4; c2++) sh += abs(N[r][c2]);
        float4x4 A = N; A[0][0] += sh; A[1][1] += sh; A[2][2] += sh; A[3][3] += sh;
        [loop] for (int it = 0; it < 6; it++)   // A^64 by repeated squaring (normalised), then power iteration
        {
            A = mul(A, A); float nn = 0;
            [unroll] for (int r2 = 0; r2 < 4; r2++) [unroll] for (int c3 = 0; c3 < 4; c3++) nn += abs(A[r2][c3]);
            A /= max(nn, 1e-30);
        }
        [loop] for (int it2 = 0; it2 < 8; it2++) { q = mul(A, q); q /= max(length(q), 1e-30); }
        if (q.x < 0) q = -q;
        float lam = dot(q, mul(N, q));
        float E = (S[16] - n * dot(mc, mc)) + (S[17] - n * dot(mp, mp)) - 2.0 * lam;
        rel = sqrt(max(E, 0.0) / n) / max(mc.z, 1e-3);
        R = QuatToM(q); t = mp - mul(R, mc);
        ang = 2.0 * acos(saturate(abs(q.x)));
    }
    bool fitOk = !cut && hasPrev && !nofit && n >= 64 && Median() > 0 && rel < RelMax && ang < AngMax && length(t) < TransMax * 3.0;
    // cut detection: depth statistics of this frame vs the previous one (same pixels, pose independent) changed a lot
    // AND the correspondences disagree (few consistent among the reprojected, or a large residual with many samples)
    float ncand = S[18], ratio = ncand > 0 ? n / ncand : 1.0;
    float dLog = (S[20] >= 256 && S[22] >= 256) ? abs(S[19] / S[20] - S[21] / S[22]) : 0.0;
    float dBg = abs(S[20] - S[22]) / max((float)(W4 * H4), 1.0);
    bool changed = cutDepth > 0 && (dLog > cutDepth || dBg > CUT_BG_);
    bool disagree = (cutRatio > 0 && ncand >= 256 && ratio < cutRatio) || (cutRel > 0 && n >= 256 && rel > cutRel);
    bool cutDet = !cut && hasPrev && !nofit && !fitOk && changed && disagree;
    float age = PoseF(PO_AGE), resets = PoseF(PO_RESETS), fails = PoseF(PO_FAILS), streak = PoseF(PO_STREAK);
    float nCutDet = PoseF(PO_CUTDET), nStrk = PoseF(PO_STRKRES), nCoast = PoseF(PO_COASTED), nHard = PoseF(PO_HARD);
    float4 qv = float4(PoseF(PO_VQ), PoseF(PO_VQ + 1), PoseF(PO_VQ + 2), PoseF(PO_VQ + 3)); float3 tv = float3(PoseF(PO_VT), PoseF(PO_VT + 1), PoseF(PO_VT + 2));
    if (!(dot(qv, qv) > 0.5)) { qv = float4(1, 0, 0, 0); tv = 0; }
    uint mode = 0, reason = 0;   // mode 0 reset, 1 tracked (fit), 2 coast
    if (cut || !hasPrev) { mode = 0; reason = 1; nHard += 1; }
    else if (cutDet) { mode = 0; reason = 3; nCutDet += 1; }
    else if (fitOk) { mode = 1; reason = 0; }
    else
    {
        streak += 1; if (!nofit) fails += 1;
        if (streak >= (float)streakMax) { mode = 0; reason = 2; nStrk += 1; }
        else { mode = 2; reason = nofit ? 5 : 4; nCoast += 1; }
    }
    float3 P0 = float3(PoseF(0), PoseF(1), PoseF(2));
    float3x3 R0 = transpose(float3x3(PoseF(3), PoseF(4), PoseF(5), PoseF(6), PoseF(7), PoseF(8), PoseF(9), PoseF(10), PoseF(11)));   // columns right, up, fwd
    float3 Pw = 0, Rr = float3(1, 0, 0), Ru = float3(0, 1, 0), Rf = float3(0, 0, 1);
    if (mode != 0)
    {
        float3x3 Rv = QuatToM(qv), Rw = R0; Pw = P0;
        uint steps = min(gapX + (mode == 2 ? 1u : 0u), 16u);   // skipped frames (+ this one when coasting): constant velocity
        [loop] for (uint k5 = 0; k5 < steps; k5++) { Pw = mul(Rw, tv) + Pw; Rw = mul(Rw, Rv); }
        if (mode == 1) { Pw = mul(Rw, t) + Pw; Rw = mul(Rw, R); }   // cam(cur) -> cam(prev) -> world
        float3 f = normalize(float3(Rw[0][2], Rw[1][2], Rw[2][2]));
        float3 r = float3(Rw[0][0], Rw[1][0], Rw[2][0]); r = normalize(r - f * dot(r, f));
        Rf = f; Rr = r; Ru = cross(f, r);
        if (mode == 1) { age += 1; streak = 0; qv = q; tv = t; }
        else if (mode == 2) { tv *= 0.75; qv = normalize(lerp(float4(1, 0, 0, 0), qv, 0.75)); }   // [voxstab] damp coast velocity
    }
    else { age = 0; streak = 0; resets += 1; qv = float4(1, 0, 0, 0); tv = 0; }
    PoseSt(0, Pw.x); PoseSt(1, Pw.y); PoseSt(2, Pw.z);
    PoseSt(3, Rr.x); PoseSt(4, Rr.y); PoseSt(5, Rr.z);
    PoseSt(6, Ru.x); PoseSt(7, Ru.y); PoseSt(8, Ru.z);
    PoseSt(9, Rf.x); PoseSt(10, Rf.y); PoseSt(11, Rf.z);
    PoseSt(PO_VALID, mode != 0 ? 1.0 : 0.0); PoseSt(PO_REL, min(rel, 9.0)); PoseSt(PO_N, n); PoseSt(PO_AGE, age);
    PoseSt(PO_RESETS, resets); PoseSt(PO_FAILS, fails); PoseSt(PO_HASPREV, 1.0);
    PoseSt(PO_VQ, qv.x); PoseSt(PO_VQ + 1, qv.y); PoseSt(PO_VQ + 2, qv.z); PoseSt(PO_VQ + 3, qv.w);
    PoseSt(PO_VT, tv.x); PoseSt(PO_VT + 1, tv.y); PoseSt(PO_VT + 2, tv.z);
    PoseSt(PO_STREAK, streak); PoseSt(PO_COAST, mode == 2 ? 1.0 : 0.0); PoseSt(PO_REASON, (float)reason);
    PoseSt(PO_CUTDET, nCutDet); PoseSt(PO_STRKRES, nStrk); PoseSt(PO_COASTED, nCoast); PoseSt(PO_HARD, nHard);
    PoseSt(PO_RATIO, ratio); PoseSt(PO_DLOG, dLog); PoseSt(PO_DBG, dBg);
}

// ======================================================================================================
// [voxmem] debug views into Dbg (net res, uint per pixel: depth 20 bit | rgb 4:4:4, 0xffffffff = empty).
// Composited by the plugin's final-output pass only (never into net input / history).
// ======================================================================================================
uint EncDbg(float d01, float3 c)
{
    uint3 q = (uint3)(saturate(c) * 15.0 + 0.5);
    return ((uint)(saturate(d01) * 1048575.0) << 12) | (q.x << 8) | (q.y << 4) | q.z;
}
[numthreads(64, 1, 1)]
void CSDbgClear(uint3 id : SV_DispatchThreadID)
{
    if (id.x < W * H) Dbg.Store(id.x * 4, 0xffffffffu);
}
float3 VoxCol(float4 Lw) { return pow(saturate(HdrMode() ? Lw.xyz / (1.0 + Lw.xyz) : Lw.xyz), 1.0 / 2.2) * (0.3 + 0.7 * saturate(Lw.w / 16.0)); }
// view "voxel memory": each pixel looks up the voxel under its surface point (finest cascade first);
// colour = stored radiance * confidence, magenta = no voxel, border = pose state (green tracked, red fresh/reset)
[numthreads(8, 8, 1)]
void CSDbgView(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= W || id.y >= H) return;
    LoadCam();
    uint i = id.y * W + id.x;
    float3 col = float3(0.05, 0.05, 0.12);
    float zl = ZlAt(i);
    if (ZlOk(zl))
    {
        col = float3(0.35, 0.0, 0.35);
        float z = DepthM(i);
        float3 Pp = Unproject((float)id.x, (float)id.y, z);
        [loop] for (int c = 0; c < NC_; c++)
        {
            int3 v = (int3)floor(Pp / VS(c));
            if (!InBox(c, v)) continue;
            uint g = SlotIndex(c, v);
            float4 Lw = LdVox(g);
            if (VKey.Load(g * 4) == PackKey(v) && Lw.w > 0) { col = VoxCol(Lw); break; }
        }
    }
    uint bd = min(min(id.x, W - 1 - id.x), min(id.y, H - 1 - id.y));
    if (bd < 3)
        col = (Flags & 1) ? (PoseF(PO_VALID) > 0.5 ? (PoseF(PO_COAST) > 0.5 ? float3(1, 0.5, 0) : float3(0, 1, 0)) : float3(1, 0, 0)) : float3(0.5, 0.5, 0.5);   // [voxstab] orange = coasting
    else if (bd < 6 && (Flags & 1))   // inner bar: age (frames with tracked pose, saturates at 255) along the top
        col = (id.y < 6 && (float)id.x / (float)W < saturate(PoseF(PO_AGE) / 255.0)) ? float3(1, 1, 0) : col;
    Dbg.Store(i * 4, EncDbg(0, col));
}
// view "voxel 3rd person": orbit camera 4 m behind / 2 m above the estimated game camera, game FOV
void OrbitCam(out float3 O, out float3 F, out float3 Rt, out float3 U)
{
    O = CamPos - 4.0 * CamFwd + 2.0 * CamUp;
    F = normalize(CamPos + 3.0 * CamFwd - O);
    Rt = normalize(cross(CamUp, F));
    U = cross(F, Rt);
}
void SplatPt(float3 X, float3 col, int rad)
{
    float3 O, F, Rt, U; OrbitCam(O, F, Rt, U);
    float3 rel = X - O; float zc = dot(rel, F);
    if (zc < 0.05) return;
    float sx = ((dot(rel, Rt) / zc) / (Th * Asp) + 1.0) * 0.5 * (float)W, sy = (1.0 - (dot(rel, U) / zc) / Th) * 0.5 * (float)H;
    int ix = (int)floor(sx), iy = (int)floor(sy);
    uint e = EncDbg(zc / 64.0, col * (1.0 - 0.6 * saturate(zc / 40.0)));
    for (int dy = -rad; dy <= rad; dy++)
        for (int dx = -rad; dx <= rad; dx++)
        {
            int x = ix + dx, y = iy + dy;
            if (x < 0 || y < 0 || x >= (int)W || y >= (int)H) continue;
            uint dummy; Dbg.InterlockedMin(((uint)y * W + (uint)x) * 4, e, dummy);
        }
}
[numthreads(64, 1, 1)]
void CSDbgSplat(uint3 id : SV_DispatchThreadID)
{
    uint gi = id.x;
    if (gi >= NC_ * N3_) return;
    LoadCam();
    int c = (int)(gi / N3_); uint s = gi - (uint)c * N3_;
    int3 sv = int3((int)(s & 63), (int)((s >> 6) & 63), (int)(s >> 12));
    int3 bm = BoxMin(c);
    int3 v = bm + ((sv - bm) & (N_ - 1));
    float4 Lw = LdVox(gi);
    if (VKey.Load(gi * 4) != PackKey(v) || !(Lw.w > 0)) return;
    float vs = VS(c);
    float3 C = ((float3)v + 0.5) * vs;
    if (c > 0 && InBox(c - 1, (int3)floor(C / VS(c - 1)))) return;   // finer cascade covers it
    float3 O, F, Rt, U; OrbitCam(O, F, Rt, U);
    float zc = max(dot(C - O, F), 0.05);
    int rad = (int)clamp(ceil(vs / (zc * 2.0 * Th / (float)H) * 0.5), 0.0, 3.0);
    SplatPt(C, VoxCol(Lw), rad);
}
// game camera: position marker + frustum (4 edges to 2 m, far rectangle), yellow; drawn on top (depth 0)
[numthreads(256, 1, 1)]
void CSDbgFrustum(uint3 id : SV_DispatchThreadID)
{
    LoadCam();
    uint k = id.x, seg = k / 32; float u = ((float)(k & 31) + 0.5) / 32.0;
    float zf = 2.0;
    float2 cs[4] = { float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, 1) };
    float3 X;
    if (seg < 4)
    {
        float2 c0 = cs[seg];
        X = CamPos + u * zf * (CamFwd + c0.x * Th * Asp * CamRight + c0.y * Th * CamUp);
    }
    else if (seg < 8)
    {
        float2 a = cs[seg - 4], b = cs[(seg - 3) & 3], c1 = lerp(a, b, u);
        X = CamPos + zf * (CamFwd + c1.x * Th * Asp * CamRight + c1.y * Th * CamUp);
    }
    else return;
    float3 O, F, Rt, U; OrbitCam(O, F, Rt, U);
    float3 rel = X - O; float zc = dot(rel, F);
    if (zc < 0.05) return;
    float sx = ((dot(rel, Rt) / zc) / (Th * Asp) + 1.0) * 0.5 * (float)W, sy = (1.0 - (dot(rel, U) / zc) / Th) * 0.5 * (float)H;
    int ix = (int)floor(sx), iy = (int)floor(sy);
    bool pos = (seg < 4 && (k & 31) == 0);
    int rad = pos ? 3 : 0;
    float3 col = pos ? float3(1, 0.3, 0) : float3(1, 1, 0);
    for (int dy = -rad; dy <= rad; dy++)
        for (int dx = -rad; dx <= rad; dx++)
        {
            int x = ix + dx, y = iy + dy;
            if (x < 0 || y < 0 || x >= (int)W || y >= (int)H) continue;
            Dbg.Store(((uint)y * W + (uint)x) * 4, EncDbg(0, col));
        }
}
