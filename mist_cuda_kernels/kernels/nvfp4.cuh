#ifndef MIST_NVFP4_CUH
#define MIST_NVFP4_CUH

#include <cstdint>

namespace mist {

/// Two 4-bit E2M1 codes per byte: CUDA 13.2's `cuda_fp4.h` stores a pair of fp4 numbers in the 8-bit `__nv_fp4x2_storage_t`.
constexpr std::uint32_t nvfp4_elements_per_packed_byte = 2;
/// NVFP4 scales 16-element blocks (`.claude/rules/mist_models.md`: "NVFP4 in 16-element blocks").
constexpr std::uint32_t nvfp4_elements_per_block = 16;

}

#endif
