#ifndef MIST_PAIRED_FP8_E4M3_AND_BF16_PROJECTIONS_TILES_CUH
#define MIST_PAIRED_FP8_E4M3_AND_BF16_PROJECTIONS_TILES_CUH

#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "fp8_e4m3_mma_projection.cuh"
#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"
#include "mma_projection_tile.cuh"
#include "projection_output_segments.cuh"

namespace mist {

template <typename Fp8E4m3Shape, typename Bf16Shape>
struct PairedTileShapes {
    static_assert(Fp8E4m3Shape::kind == Bf16Shape::kind);
    static_assert(Fp8E4m3Shape::threads == Bf16Shape::threads);
    static_assert(Fp8E4m3Shape::rows == Bf16Shape::rows);
    static_assert(Fp8E4m3Shape::columns == Bf16Shape::columns);

    static constexpr std::uint32_t threads = Fp8E4m3Shape::threads;
    static constexpr std::size_t largest_staging_bytes = sizeof(typename Fp8E4m3Shape::Staging) > sizeof(typename Bf16Shape::Staging)
        ? sizeof(typename Fp8E4m3Shape::Staging)
        : sizeof(typename Bf16Shape::Staging);
};

struct Fp8E4m3SplitOutputProjectionOperands {
    const __nv_fp8_e4m3* input_code_rows;
    TokenScales<const float> token_scales;
    WeightCodeRows<const __nv_fp8_e4m3> weight_code_rows;
    OutputChannelScales<const float> output_channel_scales;
    OutputColumnCount output_column_count;
    ProjectionOutputSegments output_segments;
};

struct Bf16ProjectionOperands {
    PairedBf16InputRows<const __nv_bfloat16> input_rows;
    PairedBf16Weight<const __nv_bfloat16> weight;
    PairedBf16OutputColumnCount output_column_count;
    PairedBf16OutputRows<__nv_bfloat16> output_rows;
};

struct Fp8E4m3ProjectionTensorMapOperands {
    const RowGridOperandTensorMaps* tensor_maps;
    TokenScales<const float> token_scales;
    OutputChannelScales<const float> output_channel_scales;
    OutputColumnCount output_column_count;
    ProjectionOutputSegments output_segments;
};

struct Bf16ProjectionTensorMapOperands {
    const RowGridOperandTensorMaps* tensor_maps;
    PairedBf16OutputColumnCount output_column_count;
    PairedBf16OutputRows<__nv_bfloat16> output_rows;
};

struct PairedProjectionShape {
    InputColumnCount input_column_count;
    RowCount row_count;
};

template <typename Fp8E4m3Shape, typename Bf16Shape>
__device__ inline void project_tile_of_either_paired_projection(
    const Fp8E4m3SplitOutputProjectionOperands& fp8_e4m3,
    const Bf16ProjectionOperands& bf16,
    const PairedProjectionShape rows,
    typename Fp8E4m3Shape::Staging& fp8_e4m3_staging,
    typename Bf16Shape::Staging& bf16_staging)
{
    const std::uint32_t bf16_column_tile_count = (bf16.output_column_count.value + Bf16Shape::columns - 1) / Bf16Shape::columns;

    if (blockIdx.y < bf16_column_tile_count) {
        project_mma_tile_at<Bf16Shape>(
            bf16.input_rows.elements,
            WeightRows<const __nv_bfloat16> {bf16.weight.elements},
            rows.input_column_count,
            OutputColumnCount {bf16.output_column_count.value},
            rows.row_count,
            ProjectionTileIndex {blockIdx.x, blockIdx.y},
            bf16_staging,
            ProjectionOutputStore {
                SumAsOutputValue {},
                [&bf16](const ProjectionOutputElement element, const float value) {
                    bf16.output_rows.elements[element.projection_output_offset] = __float2bfloat16_rn(value);
                },
            });
    } else {
        project_fp8_e4m3_rows_on_tensor_cores_at<Fp8E4m3Shape>(
            fp8_e4m3.input_code_rows,
            fp8_e4m3.token_scales,
            fp8_e4m3.weight_code_rows,
            fp8_e4m3.output_channel_scales,
            rows.input_column_count,
            fp8_e4m3.output_column_count,
            rows.row_count,
            ProjectionTileIndex {blockIdx.x, blockIdx.y - bf16_column_tile_count},
            fp8_e4m3_staging,
            [&](const ProjectionOutputElement element, const float scaled_sum) {
                store_into_output_segment(fp8_e4m3.output_segments, element, scaled_sum);
            });
    }
}


template <typename Fp8E4m3Shape, typename Bf16Shape>
__device__ inline void project_tile_of_either_paired_projection_staged_by_tma(
    const Fp8E4m3ProjectionTensorMapOperands& fp8_e4m3,
    const Bf16ProjectionTensorMapOperands& bf16,
    const PairedProjectionShape rows,
    typename Fp8E4m3Shape::Staging& fp8_e4m3_staging,
    typename Bf16Shape::Staging& bf16_staging)
{
    const std::uint32_t bf16_column_tile_count = (bf16.output_column_count.value + Bf16Shape::columns - 1) / Bf16Shape::columns;

    if (blockIdx.y < bf16_column_tile_count) {
        project_row_grid_mma_tile_staged_by_tma<Bf16Shape>(
            *bf16.tensor_maps,
            rows.input_column_count,
            OutputColumnCount {bf16.output_column_count.value},
            rows.row_count,
            ProjectionTileIndex {blockIdx.x, blockIdx.y},
            bf16_staging,
            ProjectionOutputStore {
                SumAsOutputValue {},
                [&bf16](const ProjectionOutputElement element, const float value) {
                    bf16.output_rows.elements[element.projection_output_offset] = __float2bfloat16_rn(value);
                },
            });
    } else {
        project_fp8_e4m3_rows_staged_by_tma_at<Fp8E4m3Shape>(
            *fp8_e4m3.tensor_maps,
            fp8_e4m3.token_scales,
            fp8_e4m3.output_channel_scales,
            rows.input_column_count,
            fp8_e4m3.output_column_count,
            rows.row_count,
            ProjectionTileIndex {blockIdx.x, blockIdx.y - bf16_column_tile_count},
            fp8_e4m3_staging,
            [&](const ProjectionOutputElement element, const float scaled_sum) {
                store_into_output_segment(fp8_e4m3.output_segments, element, scaled_sum);
            });
    }
}
}

#endif
