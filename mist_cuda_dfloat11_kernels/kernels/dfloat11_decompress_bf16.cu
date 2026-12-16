#include <cstdint>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <vector_types.h>

#include "bf16_pairs.cuh"
#include "dependent_launch.cuh"

namespace {

constexpr std::uint32_t dfloat11_block_threads = 256U;
constexpr std::uint32_t dfloat11_vector_elements = 8U;
constexpr std::uint32_t dfloat11_vectors_per_thread = 8U;
constexpr std::uint32_t dfloat11_elements_per_block =
    dfloat11_block_threads * dfloat11_vectors_per_thread * dfloat11_vector_elements;
constexpr std::uint32_t codebook_word_count = 216U;
constexpr std::uint32_t codebook_first_code_word_offset = 128U;
constexpr std::uint32_t codebook_end_code_word_offset = 136U;
constexpr std::uint32_t codebook_symbol_offsets_word_offset = 144U;
constexpr std::uint32_t codebook_ordered_symbols_word_offset = 152U;
constexpr std::uint32_t secondary_length_count = 8U;
constexpr std::uint32_t secondary_base_length = 9U;
constexpr std::uint32_t secondary_max_shift = 7U;
constexpr std::uint32_t primary_lut_shift = 8U;
constexpr std::uint32_t bits_per_word = 32U;
constexpr std::uint32_t bit_word_shift = 5U;
constexpr std::uint32_t bit_in_word_mask = 31U;
constexpr std::uint32_t peek16_shift = 48U;
constexpr std::uint32_t u16_mask = 0xFFFFU;
constexpr std::uint32_t u8_mask = 0xFFU;
constexpr std::uint32_t sign_mantissa_sign_mask = 0x80U;
constexpr std::uint32_t sign_mantissa_mantissa_mask = 0x7FU;
constexpr std::uint32_t bf16_sign_shift = 8U;
constexpr std::uint32_t bf16_exponent_shift = 7U;
constexpr std::uint32_t byte_shift_bits = 8U;
constexpr std::uint32_t half_word_shift_bits = 16U;
constexpr std::uint32_t bytes_per_u32_mask = 3U;
constexpr std::uint32_t bytes_per_u32_shift = 2U;

struct CodebookWords {
    const std::uint32_t* elements;
};

struct SignMantissa {
    const std::uint8_t* elements;
};

struct ExponentBitstream {
    const std::uint32_t* elements;
};

struct BlockBitOffsets {
    const std::uint32_t* elements;
};

struct ThreadBitOffsets {
    const std::uint32_t* elements;
};

struct ElementCount {
    std::uint32_t value;
};

struct DecodedExponent {
    std::uint32_t exponent;
    std::uint32_t bit_length;
};

__device__ inline std::uint32_t peek_16_bits(
    const std::uint32_t* const bitstream,
    const std::uint64_t bit_cursor)
{
    const std::uint64_t word_index = bit_cursor >> bit_word_shift;
    const auto bit_in_word = static_cast<std::uint32_t>(bit_cursor & bit_in_word_mask);
    const std::uint64_t hi_word = bitstream[word_index];
    const std::uint64_t lo_word = bitstream[word_index + 1ULL];
    const std::uint64_t window = (hi_word << bits_per_word) | lo_word;
    return static_cast<std::uint32_t>((window << bit_in_word) >> peek16_shift) & u16_mask;
}

__device__ inline DecodedExponent decode_exponent(
    const std::uint32_t (&smem_codebook)[codebook_word_count],
    const std::uint32_t peek16)
{
    const std::uint32_t top8 = peek16 >> primary_lut_shift;
    const std::uint32_t lut_word = smem_codebook[top8 >> 1U];
    const std::uint32_t entry = (lut_word >> ((top8 & 1U) * half_word_shift_bits)) & u16_mask;
    const std::uint32_t primary_len = entry & u8_mask;
    if (primary_len != 0U) {
        return DecodedExponent {entry >> byte_shift_bits, primary_len};
    }

    for (std::uint32_t idx = 0U; idx < secondary_length_count; ++idx) {
        const std::uint32_t candidate = peek16 >> (secondary_max_shift - idx);
        const std::uint32_t first_code = smem_codebook[codebook_first_code_word_offset + idx];
        const std::uint32_t end_code = smem_codebook[codebook_end_code_word_offset + idx];
        if (candidate >= first_code && candidate < end_code) {
            const std::uint32_t sym_pos =
                smem_codebook[codebook_symbol_offsets_word_offset + idx] + (candidate - first_code);
            const std::uint32_t packed =
                smem_codebook[codebook_ordered_symbols_word_offset + (sym_pos >> bytes_per_u32_shift)];
            const std::uint32_t symbol =
                (packed >> ((sym_pos & bytes_per_u32_mask) * byte_shift_bits)) & u8_mask;
            return DecodedExponent {symbol, secondary_base_length + idx};
        }
    }

    return DecodedExponent {0U, 1U};
}

__device__ inline std::uint16_t combine_bf16_bits(const std::uint8_t sign_mantissa, const DecodedExponent decoded)
{
    const std::uint32_t sign_mantissa_bits = sign_mantissa;
    const std::uint32_t bits = ((sign_mantissa_bits & sign_mantissa_sign_mask) << bf16_sign_shift) |
        (decoded.exponent << bf16_exponent_shift) | (sign_mantissa_bits & sign_mantissa_mantissa_mask);
    return static_cast<std::uint16_t>(bits);
}

}

extern "C" __global__ void __launch_bounds__(dfloat11_block_threads) dfloat11_decompress_bf16(
    const CodebookWords codebook_words,
    const SignMantissa sign_mantissa,
    const ExponentBitstream exponent_bitstream,
    const BlockBitOffsets block_bit_offsets,
    const ThreadBitOffsets thread_bit_offsets,
    const ElementCount element_count,
    __nv_bfloat16* const output_bf16,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ std::uint32_t smem_codebook[codebook_word_count];

    const std::uint32_t tid = threadIdx.x;
    if (tid < codebook_word_count) {
        smem_codebook[tid] = codebook_words.elements[tid];
    }
    __syncthreads();

    const std::uint32_t block_index = blockIdx.x;
    const std::uint32_t block_element_base = block_index * dfloat11_elements_per_block;
    if (block_element_base >= element_count.value) {
        return;
    }

    const std::uint64_t global_thread =
        (static_cast<std::uint64_t>(block_index) * dfloat11_block_threads) + tid;
    std::uint64_t bit_cursor =
        static_cast<std::uint64_t>(block_bit_offsets.elements[block_index]) +
        static_cast<std::uint64_t>(thread_bit_offsets.elements[global_thread]);

    const bool output_aligned = mist::is_uint4_aligned(output_bf16);
    std::uintptr_t sign_mantissa_address = 0U;
    std::memcpy(
        &sign_mantissa_address,
        static_cast<const void*>(&sign_mantissa.elements),
        sizeof(sign_mantissa_address));
    const bool sign_mantissa_aligned = (sign_mantissa_address % sizeof(uint2)) == 0U;

    for (std::uint32_t vec_idx = 0U; vec_idx < dfloat11_vectors_per_thread; ++vec_idx) {
        const std::uint32_t vector_base =
            block_element_base + (((vec_idx * dfloat11_block_threads) + tid) * dfloat11_vector_elements);
        if (vector_base >= element_count.value) {
            break;
        }

        if (vector_base + dfloat11_vector_elements <= element_count.value && output_aligned && sign_mantissa_aligned) {
            std::uint8_t sign_mantissa_bytes[dfloat11_vector_elements] {};
            uint2 raw_sign_mantissa {};
            std::memcpy(
                &raw_sign_mantissa,
                __builtin_assume_aligned(sign_mantissa.elements + vector_base, sizeof(uint2)),
                sizeof(raw_sign_mantissa));
            std::memcpy(&sign_mantissa_bytes[0], &raw_sign_mantissa, sizeof(raw_sign_mantissa));

            std::uint16_t decoded_bits[dfloat11_vector_elements] {};
#pragma unroll
            for (std::uint32_t lane = 0U; lane < dfloat11_vector_elements; ++lane) {
                const DecodedExponent dec = decode_exponent(
                    smem_codebook, peek_16_bits(exponent_bitstream.elements, bit_cursor));
                bit_cursor += dec.bit_length;
                decoded_bits[lane] = combine_bf16_bits(sign_mantissa_bytes[lane], dec);
            }

            uint4 packed_out {};
            std::memcpy(&packed_out, &decoded_bits[0], sizeof(packed_out));
            std::memcpy(
                __builtin_assume_aligned(output_bf16 + vector_base, sizeof(uint4)),
                &packed_out,
                sizeof(packed_out));
        } else {
            for (std::uint32_t lane = 0U; lane < dfloat11_vector_elements; ++lane) {
                const std::uint32_t elem_idx = vector_base + lane;
                if (elem_idx >= element_count.value) {
                    break;
                }
                const DecodedExponent dec = decode_exponent(
                    smem_codebook, peek_16_bits(exponent_bitstream.elements, bit_cursor));
                bit_cursor += dec.bit_length;
                const std::uint16_t bf16_bits = combine_bf16_bits(sign_mantissa.elements[elem_idx], dec);
                __nv_bfloat16 bf16_val {};
                std::memcpy(&bf16_val, &bf16_bits, sizeof(bf16_val));
                output_bf16[elem_idx] = bf16_val;
            }
        }
    }
}
