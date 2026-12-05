/// Fraction bits the truncated fused dot-product-add of one BF16 m16n8k16 or FP8 E4M3 m16n8k32 RTX Blackwell tensor-core instruction keeps below its largest term exponent (MMA-Sim, Microsoft Research, arXiv 2511.10909, commit `b953d74`).
pub const FUSED_SUM_FRACTION_BITS: i32 = 25;

/// Fraction bits the truncated fused dot-product-add of one block-scaled NVFP4 m16n8k64 RTX Blackwell tensor-core instruction keeps below its largest term exponent, its terms the scaled 16-element block products (MMA-Sim, Microsoft Research, arXiv 2511.10909, commit `b953d74`).
pub const BLOCK_SCALED_FUSED_SUM_FRACTION_BITS: i32 = 35;

/// The exponent a zero term takes in the BF16 and FP8 E4M3 fused sums when they align to their largest term exponent (MMA-Sim, Microsoft Research, arXiv 2511.10909, commit `b953d74`).
pub const ZERO_TERM_ALIGNMENT_EXPONENT: i32 = -133;

/// The exponent a zero term takes in the block-scaled NVFP4 fused sum when it aligns to its largest term exponent (MMA-Sim, Microsoft Research, arXiv 2511.10909, commit `b953d74`).
pub const BLOCK_SCALED_ZERO_TERM_ALIGNMENT_EXPONENT: i32 = -139;

/// The K of `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, the instruction of CUTLASS's `SM80_16x8x16_F32BF16BF16F32_TN` atom that the BF16 projections run (`vendor/cutlass/include/cute/arch/mma_sm80.hpp`).
pub const BF16_PRODUCTS_PER_OUTPUT_PER_INSTRUCTION: usize = 16;

/// The K of `mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32`, the instruction of CUTLASS's `SM120_16x8x32_TN<float_e4m3_t, float_e4m3_t, float>` atom that the FP8 W8A8 projections run (`vendor/cutlass/include/cute/arch/mma_sm120.hpp`).
pub const FP8_E4M3_PRODUCTS_PER_OUTPUT_PER_INSTRUCTION: usize = 32;

/// The `scale_vec::4X` of `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`, four 16-element blocks over its K of 64, the instruction of CUTLASS's `SM120_16x8x64_TN_VS<float_e2m1_t, float_e2m1_t, float, float_ue4m3_t, 16>` atom that the NVFP4 projections run (`vendor/cutlass/include/cute/arch/mma_sm120.hpp`).
pub const NVFP4_BLOCKS_PER_INSTRUCTION: usize = 4;

/// The smallest normal exponent of bfloat16, whose 8-bit exponent field is binary32's: emin = 1 − 127 (IEEE 754-2019 §3.3 and Table 3.5 for binary32, with bfloat16's 1-8-7 layout).
pub const BF16_MINIMUM_NORMAL_EXPONENT: i32 = -126;

/// The smallest normal exponent of E4M3: 1 − 7, from its exponent bias of 7 (OCP 8-bit Floating Point Specification 1.0, table 1).
pub const FP8_E4M3_MINIMUM_NORMAL_EXPONENT: i32 = -6;

/// The 4 exponent and 3 mantissa bits of a UE4M3 block scale, the low 7 bits of its byte: CUTLASS declares UE4M3 unsigned, with no sign bit (`FpEncoding::UE4M3` in `vendor/cutlass/include/cutlass/exmy_base.h`).
pub const UE4M3_MAGNITUDE_MASK: u8 = 0x7f;

/// The smallest normal exponent of binary32: emin = 1 − emax (IEEE 754-2019 §3.3 and Table 3.5).
pub const F32_MINIMUM_NORMAL_EXPONENT: i32 = -126;

/// The largest exponent of binary32, emax (IEEE 754-2019 Table 3.5).
pub const F32_MAX_EXPONENT: i32 = 127;

/// The width of binary32's trailing significand field, t = p − 1 (IEEE 754-2019 Table 3.5).
pub const F32_FRACTION_BITS: u32 = 23;

/// The trailing significand field of a binary32 encoding, its low [`F32_FRACTION_BITS`] bits (IEEE 754-2019 §3.4).
pub const F32_FRACTION_MASK: u32 = 0x007f_ffff;

/// The exponent bias of binary32 (IEEE 754-2019 Table 3.5).
pub const F32_EXPONENT_BIAS: i32 = 127;

/// The sign bit of a binary32 encoding, its most significant bit (IEEE 754-2019 §3.4).
pub const F32_SIGN_BIT: u32 = 0x8000_0000;

/// The binary32 encoding of +∞: sign 0, biased exponent all ones, trailing significand 0 (IEEE 754-2019 §3.4).
pub const F32_POSITIVE_INFINITY_BITS: u32 = 0x7f80_0000;

/// The width of binary64's trailing significand field, t = p − 1 (IEEE 754-2019 Table 3.5).
pub const F64_FRACTION_BITS: u32 = 52;

/// The 11 biased exponent bits of a binary64 encoding within its leading 16 bits, below the sign bit (IEEE 754-2019 §3.4 and Table 3.5, w = 11).
pub const F64_LEADING_HALF_WORD_EXPONENT_MASK: u16 = 0x7ff0;

/// The trailing significand bits that follow the biased exponent within the leading 16 bits of a binary64 encoding: 16 − 1 − 11 (IEEE 754-2019 §3.4 and Table 3.5, w = 11).
pub const F64_LEADING_HALF_WORD_EXPONENT_SHIFT: u32 = 4;

/// The exponent bias of binary64 (IEEE 754-2019 Table 3.5).
pub const F64_EXPONENT_BIAS: i32 = 1_023;

/// The trailing significand field of a binary64 encoding, its low [`F64_FRACTION_BITS`] bits (IEEE 754-2019 §3.4).
pub const F64_FRACTION_MASK: u64 = 0x000f_ffff_ffff_ffff;

/// The leading significand bit of a normal binary64 value, implicit in its encoding, one place above its [`F64_FRACTION_BITS`] (IEEE 754-2019 §3.4).
pub const F64_IMPLICIT_LEADING_BIT: u64 = 0x0010_0000_0000_0000;
