#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "add_rms_norm_row.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "rms_norm_vectors.cuh"
#include "reductions.cuh"
#include "thread_strides.cuh"

extern "C" __global__ void add_rms_norm_rows(
    const mist::ResidualRows<const __nv_bfloat16> residual_rows,
    const mist::BranchRows<const __nv_bfloat16> branch_rows,
    const float* const norm_scale,
    const double epsilon,
    const std::uint32_t column_count,
    const mist::SumRows<__nv_bfloat16> sum_rows,
    const mist::NormalizedRows<__nv_bfloat16> normalized_rows,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;

    const mist::AddRmsNormRowsOperands operands {
        residual_rows, branch_rows, norm_scale, epsilon, column_count, sum_rows, normalized_rows};

    mist::dispatch_on_strides_per_thread<mist::rms_norm_max_vectors_per_thread>(
        column_count / mist::rms_norm_columns_per_vector, [&](const auto vectors_per_thread) {
            mist::add_rms_norm_row_of_block<decltype(vectors_per_thread)::value>(operands, warp_sums);
        });
}
