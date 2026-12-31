
cbuffer CB : register(b0) {
    uint N, K, wBuf, wOff;
    uint pad[12];
};
ByteAddressBuffer W0 : register(t0);
ByteAddressBuffer W1 : register(t1);
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0); // dst scratch (up to 270 MB, easily holds largest 85 MB layer!)
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint LoadByte(uint byteOff) {
    uint aligned = byteOff & ~3u;
    uint shift = (byteOff & 3u) * 8u;
    uint word = (wBuf == 0u) ? W0.Load(aligned) : W1.Load(aligned);
    return (word >> shift) & 0xFFu;
}

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tileN = gid.y;
    uint k = gid.x * 8u + (gtid.x >> 5); // 8 k-rows per TG (256 / 32 = 8)
    uint wn4 = gtid.x & 31u;             // 32 uints = 128 bytes per k-row
    if (k >= K) return;
    uint nBase = tileN * 128u + wn4 * 4u;
    uint packed = 0u;
    [unroll] for (uint i = 0; i < 4u; i++) {
        uint n = nBase + i;
        uint b = (n < N) ? LoadByte(wOff + n * K + k) : 0u;
        packed |= (b << (i * 8u));
    }
    uint dstOff = ((tileN * K + k) * 32u + wn4) * 4u;
    B0.Store(dstOff, packed);
}
