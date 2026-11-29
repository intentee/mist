#ifndef MIST_PROJECTION_OUTPUT_SEGMENTS_CUH
#define MIST_PROJECTION_OUTPUT_SEGMENTS_CUH

#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "linear_dot_row_tiles.cuh"

namespace mist {

constexpr std::uint32_t split_output_segment_count = MIST_SPLIT_OUTPUT_SEGMENT_COUNT;

struct ProjectionOutputSegments {
    __nv_bfloat16* output_rows[split_output_segment_count];
    std::uint32_t end_columns[split_output_segment_count];
};

struct ProjectionOutputPlacement {
    __nv_bfloat16* output_rows;
    std::uint32_t segment_column_count;
    std::uint32_t segment_column;
};

__device__ inline ProjectionOutputPlacement projection_output_placement(
    const ProjectionOutputSegments& segments,
    const std::uint32_t output_column)
{
    std::uint32_t first_column = 0;

#pragma unroll
    for (std::uint32_t segment = 0; segment + 1 < split_output_segment_count; ++segment) {
        if (output_column < segments.end_columns[segment]) {
            return ProjectionOutputPlacement {
                segments.output_rows[segment], segments.end_columns[segment] - first_column, output_column - first_column};
        }

        first_column = segments.end_columns[segment];
    }

    return ProjectionOutputPlacement {
        segments.output_rows[split_output_segment_count - 1],
        segments.end_columns[split_output_segment_count - 1] - first_column,
        output_column - first_column};
}

__device__ inline void store_into_output_segment(
    const ProjectionOutputSegments& output_segments,
    const OutputColumnCount output_column_count,
    const ProjectionOutputElement element,
    const float value)
{
    const ProjectionOutputPlacement placement = projection_output_placement(output_segments, element.output_column);

    placement.output_rows[((element.projection_output_offset / output_column_count.value) * placement.segment_column_count) + placement.segment_column] =
        __float2bfloat16_rn(value);
}
}

#endif
