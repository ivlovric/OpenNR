// OpenNR Klein Diffuser: Per-GPU Vendor Macro Presets (Intel / NVIDIA / AMD)
// Compile with -DGPU_VENDOR_INTEL, -DGPU_VENDOR_NVIDIA, or -DGPU_VENDOR_AMD.
// Default (no define) targets Intel Arc Xe2 (Wave16) with runtime fallback for Wave32/Wave64.
#pragma once

#if !defined(GPU_VENDOR_INTEL) && !defined(GPU_VENDOR_NVIDIA) && !defined(GPU_VENDOR_AMD)
  #define GPU_VENDOR_INTEL 1
#endif

#if defined(GPU_VENDOR_INTEL)
  // Intel Arc (Xe / Xe2 B580): native Wave16, XMX 8x16x16 FP16 & 8x32x16 INT8, 128 KB SLM/Xe-core
  #define GPU_VENDOR_NAME "INTEL"
  #define GPU_WAVE_SIZE   16u
  #define LIN_BM          128u
  #define LIN_BN          128u
  #define LIN_BK          32u
  #define LIN_DOUBLE_BUF  1
  #define LIN_L2_SWIZZLE  8u
  #define FA_BQ           128u
  #define FA_BK           64u
  #define VAE_ATTN_BQ     32u
  #define VAE_ATTN_BK     64u
  #define CS62_BM         64u
  #define CS62_BN         64u
  #define CS62_BK         32u
#elif defined(GPU_VENDOR_NVIDIA)
  // NVIDIA RTX (Ada/Blackwell): native Wave32, Tensor Core 8x16x16 FP16 & 8x32x16 INT8
  #define GPU_VENDOR_NAME "NVIDIA"
  #define GPU_WAVE_SIZE   32u
  #define LIN_BM          128u
  #define LIN_BN          128u
  #define LIN_BK          32u
  #define LIN_DOUBLE_BUF  1
  #define LIN_L2_SWIZZLE  8u
  #define FA_BQ           128u
  #define FA_BK           64u
  #define VAE_ATTN_BQ     32u
  #define VAE_ATTN_BK     64u
  #define CS62_BM         64u
  #define CS62_BN         64u
  #define CS62_BK         32u
#elif defined(GPU_VENDOR_AMD)
  // AMD RDNA3/RDNA4: Wave32 preferred (WMMA 16x16x16 / dx::linalg 8x16x16), 64 KB LDS/WGP
  // AMD RDNA4 (RX 9000) + Agility SDK retail 26.20.12.04: compute shaders get only the DEFAULT
  // groupshared size of 32 KB (32768 bytes). No variable groupshared memory beyond the default,
  // and [GroupSharedLimit] cannot raise it above 32 KB. Every AMD variant must stay <= 32768 bytes
  // (checked by tests/check_amd_slm32.py). As of this preset all AMD variants already fit:
  // flash_attn_bq128 32768, conv2d_sm610 29568, vae_mid_attn 26624, flash_attn_bq128_i8 24832,
  // temporal halo conv 24448, W8A8/W4A8 GEMM 26112 (double-buffered), temporal conv 12544. Tile macros below are
  // documentation only (the shaders hardcode their tiles), so they are left unchanged.
  #define GPU_SLM_LIMIT_BYTES 32768u
  #define GPU_VENDOR_NAME "AMD"
  #define GPU_WAVE_SIZE   32u
  #define LIN_BM          128u
  #define LIN_BN          128u
  #define LIN_BK          32u
  #define LIN_DOUBLE_BUF  1
  #define LIN_L2_SWIZZLE  4u
  #define FA_BQ           128u
  #define FA_BK           64u
  #define VAE_ATTN_BQ     32u
  #define VAE_ATTN_BK     64u
  #define CS62_BM         64u
  #define CS62_BN         64u
  #define CS62_BK         32u
#endif
