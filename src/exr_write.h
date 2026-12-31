#pragma once

#include <vector>

namespace hairfinish {

struct ExrChannel {
    const char* name = nullptr;
    const float* data = nullptr; // height * width, row-major, top-down
};

// Uncompressed FLOAT scanline OpenEXR (single-part). Channel names should match
// hnrp/train/exr_io.py (Combined.R/G/B, Z, IndexOB.X, Motion.X/Y).
bool write_float_exr(const char* path, int width, int height,
                     const std::vector<ExrChannel>& channels);

// Game capture pack: RGB HWC + optional depth/mask/motion (interleaved vx,vy).
bool write_game_frame_exr(const char* path, int width, int height,
                          const float* rgb_hwc,
                          const float* depth_hw,
                          const float* mask_hw,
                          const float* motion_xy);

} // namespace hairfinish

namespace hairfinish {

enum class ExrPixel : int { Half = 1, Float = 2 };

struct ExrChannelT {
    const char* name = nullptr;
    const float* data = nullptr; // height * width, row-major, top-down
    ExrPixel type = ExrPixel::Float;
};

// Single-part scanline OpenEXR with per-channel HALF/FLOAT and optional ZIP compression
// (16-line blocks, zlib via miniz; standard OpenEXR predictor + byte reorder). Blocks that do
// not shrink are stored raw, as the spec allows. Returns false on any I/O error.
bool write_exr(const char* path, int width, int height,
               const std::vector<ExrChannelT>& channels, bool zip, int zip_level = 1);

} // namespace hairfinish
