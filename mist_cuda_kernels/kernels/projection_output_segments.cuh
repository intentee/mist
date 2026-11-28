#ifndef MIST_PROJECTION_OUTPUT_SEGMENTS_CUH
#define MIST_PROJECTION_OUTPUT_SEGMENTS_CUH

#include <cstdint>

#include <cuda_bf16.h>

namespace mist {

constexpr std::uint32_t projection_output_segment_count = MIST_PROJECTION_OUTPUT_SEGMENT_COUNT;

struct ProjectionOutputSegments {
    __nv_bfloat16* rows[projection_output_segment_count];
    std::uint32_t end_columns[projection_output_segment_count];
};

struct ProjectionOutputPlacement {
    __nv_bfloat16* rows;
    std::uint32_t column_count;
    std::uint32_t column;
};

__device__ inline ProjectionOutputPlacement projection_output_placement(
    const ProjectionOutputSegments& segments,
    const std::uint32_t output_column)
{
    std::uint32_t first_column = 0;

#pragma unroll
    for (std::uint32_t segment = 0; segment + 1 < projection_output_segment_count; ++segment) {
        if (output_column < segments.end_columns[segment]) {
            return ProjectionOutputPlacement {
                segments.rows[segment], segments.end_columns[segment] - first_column, output_column - first_column};
        }

        first_column = segments.end_columns[segment];
    }

    return ProjectionOutputPlacement {
        segments.rows[projection_output_segment_count - 1],
        segments.end_columns[projection_output_segment_count - 1] - first_column,
        output_column - first_column};
}

}

#endif
