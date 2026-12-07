#ifndef MIST_FP8_E4M3_MMA_PROJECTION_CUH
#define MIST_FP8_E4M3_MMA_PROJECTION_CUH

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "kernel_arguments.cuh"
#include "mma_projection_tile.cuh"

namespace mist {

template <typename Shape, typename StoreScaledSum>
__device__ inline void project_fp8_e4m3_rows_on_tensor_cores_at(
    const __nv_fp8_e4m3* const input_code_rows,
    const TokenScales<const float> token_scales,
    const WeightCodeRows<const __nv_fp8_e4m3> weight_code_rows,
    const OutputChannelScales<const float> output_channel_scales,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    const ProjectionTileIndex tile_index,
    typename Shape::Staging& staging,
    const StoreScaledSum store_scaled_sum)
{
    project_mma_tile_at<Shape>(
        input_code_rows,
        WeightRows<const __nv_fp8_e4m3> {weight_code_rows.elements},
        input_column_count,
        output_column_count,
        row_count,
        tile_index,
        staging,
        [&](const ProjectionOutputElement element, const float sum) {
            store_scaled_sum(
                element,
                __fmul_rn(
                    token_scales.elements[element.projection_output_offset / output_column_count.value],
                    __fmul_rn(output_channel_scales.elements[element.output_column], sum)));
        });
}

template <typename Shape, typename StoreScaledSum>
__device__ inline void project_fp8_e4m3_rows_staged_by_tma_at(
    const RowGridOperandTensorMaps& tensor_maps,
    const TokenScales<const float> token_scales,
    const OutputChannelScales<const float> output_channel_scales,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    const ProjectionTileIndex tile_index,
    typename Shape::Staging& staging,
    const StoreScaledSum store_scaled_sum)
{
    project_row_grid_mma_tile_staged_by_tma<Shape>(
        tensor_maps,
        input_column_count,
        output_column_count,
        row_count,
        tile_index,
        staging,
        [&](const ProjectionOutputElement element, const float sum) {
            store_scaled_sum(
                element,
                __fmul_rn(
                    token_scales.elements[element.projection_output_offset / output_column_count.value],
                    __fmul_rn(output_channel_scales.elements[element.output_column], sum)));
        });
}

template <typename Shape, typename StoreScaledSum>
__device__ inline void project_fp8_e4m3_rows_on_tensor_cores(
    const __nv_fp8_e4m3* const input_code_rows,
    const TokenScales<const float> token_scales,
    const WeightCodeRows<const __nv_fp8_e4m3> weight_code_rows,
    const OutputChannelScales<const float> output_channel_scales,
    const InputColumnCount input_column_count,
    const OutputColumnCount output_column_count,
    const RowCount row_count,
    typename Shape::Staging& staging,
    const StoreScaledSum store_scaled_sum)
{
    project_fp8_e4m3_rows_on_tensor_cores_at<Shape>(
        input_code_rows,
        token_scales,
        weight_code_rows,
        output_channel_scales,
        input_column_count,
        output_column_count,
        row_count,
        projection_tile_index_of_thread_block(),
        staging,
        store_scaled_sum);
}

}

#endif
