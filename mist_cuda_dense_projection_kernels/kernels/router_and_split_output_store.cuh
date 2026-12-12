#ifndef MIST_ROUTER_AND_SPLIT_OUTPUT_STORE_CUH
#define MIST_ROUTER_AND_SPLIT_OUTPUT_STORE_CUH

#include <cstdint>

#include "linear_dot_row_tiles.cuh"
#include "projection_output_segments.cuh"

namespace mist {

struct RouterAndSplitOutputDestination {
    float* router_logits;
    std::uint32_t router_column_count;
    ProjectionOutputSegments split_output_segments;
};

__device__ inline void store_router_or_split_output(
    const RouterAndSplitOutputDestination& destination,
    const ProjectionOutputElement element,
    const float value)
{
    if (element.output_column < destination.router_column_count) {
        destination.router_logits[(static_cast<std::uint64_t>(element.row) * destination.router_column_count) + element.output_column] = value;
    } else {
        const ProjectionOutputElement split_element {
            0U,
            element.row,
            element.output_column - destination.router_column_count,
        };
        store_into_output_segment(destination.split_output_segments, split_element, value);
    }
}

}

#endif
