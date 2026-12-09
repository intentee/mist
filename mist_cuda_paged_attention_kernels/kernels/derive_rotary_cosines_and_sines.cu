#include <cstdint>

#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"

extern "C" __global__ void derive_rotary_cosines_and_sines(
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::RotaryInverseFrequencies<const double> inverse_frequencies,
    const mist::RotatedPairCount rotated_pair_count,
    const mist::RotaryCosines<double> rotary_cosines,
    const mist::RotarySines<double> rotary_sines)
{
    cudaGridDependencySynchronize();

    const std::uint64_t token_pair = (static_cast<std::uint64_t>(blockIdx.x) * rotated_pair_count.value) + threadIdx.x;

    sincos(
        __dmul_rn(static_cast<double>(token_positions.elements[blockIdx.x]), inverse_frequencies.elements[threadIdx.x]),
        &rotary_sines.elements[token_pair],
        &rotary_cosines.elements[token_pair]);
}
