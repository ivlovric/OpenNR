// Load-time GPU repack: [N][K] INT8 -> [N/128][K/32][128][32] (ColMajor tiles for SM 6.10 MatB<I8,32,16>)
cbuffer CB : register(b0) {
    uint N, K, wBuf, wOff;
    uint pad[12];
};
ByteAddressBuffer W0 : register(t0);
ByteAddressBuffer W1 : register(t1);
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0); // dst repacked buffer
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint kTile = gid.x;            // 0 .. K/32 - 1
    uint nTile = gid.y;            // 0 .. (N+127)/128 - 1
    uint tid   = gtid.x;
    uint nIn   = tid >> 1;         // 0..127
    uint kHalf = (tid & 1u) * 16u; // 0 or 16 bytes
    uint n     = nTile * 128u + nIn;
    uint k     = kTile * 32u + kHalf;
    uint4 v = uint4(0, 0, 0, 0);
    if (n < N && k < K) {
        uint srcOff = wOff + n * K + k;
        v = (wBuf == 0u) ? W0.Load4(srcOff) : W1.Load4(srcOff);
    }
    uint kTiles = K >> 5;
    uint dstOff = ((nTile * kTiles + kTile) * 128u + nIn) * 32u + kHalf;
    B0.Store4(dstOff, v);
}
