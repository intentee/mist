#ifndef MIST_MID_SEGMENT_SNAPSHOT_SAVES_CUH
#define MIST_MID_SEGMENT_SNAPSHOT_SAVES_CUH

#include <cstdint>

#include "kernel_arguments.cuh"

namespace mist {

struct MidSegmentSnapshotIndexRange {
    std::uint32_t first;
    std::uint32_t end;
};

__device__ inline MidSegmentSnapshotIndexRange mid_segment_snapshot_range_of(const MidSegmentSnapshotSaves& saves, const std::uint32_t sequence)
{
    const std::uint32_t first = saves.sequence_snapshot_starts[sequence];
    const std::uint32_t count = saves.sequence_snapshot_counts[sequence];

    if (first > saves.snapshot_capacity || count > saves.snapshot_capacity - first) {
        __trap();
    }

    return MidSegmentSnapshotIndexRange {first, first + count};
}

__device__ inline float* mid_segment_snapshot_fragment_destination(
    const MidSegmentSnapshotSaves& saves,
    const std::uint32_t snapshot,
    const std::uint32_t fragments_per_snapshot,
    const std::uint32_t fragment)
{
    return saves.fragments[(static_cast<std::uint64_t>(snapshot) * fragments_per_snapshot) + fragment];
}

}

#endif
