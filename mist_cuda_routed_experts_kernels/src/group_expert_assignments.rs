use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS;
use crate::constants::MULTI_BLOCK_EXPERT_GROUPING_THREADS;
use crate::expert_routing::ExpertRouting;
use crate::expert_tiles::ExpertTiles;
use crate::routed_experts_buffer_argument::RoutedExpertsBufferArgument;
use crate::routed_experts_kernels_error::RoutedExpertsKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GroupExpertAssignments {
    pub token_experts: CudaDeviceRegion,
    pub routing: ExpertRouting,
    pub token_count: NonZeroU32,
    pub grouped_row_token_indices: CudaDeviceRegion,
    pub assignment_grouped_row_indices: CudaDeviceRegion,
    pub block_histograms: CudaDeviceRegion,
    pub expert_tiles: ExpertTiles,
}

impl GroupExpertAssignments {
    pub(crate) const fn block_count(&self) -> u32 {
        let assignment_count = self
            .token_count
            .saturating_mul(self.routing.experts_per_token)
            .get();
        let blocks = assignment_count.div_ceil(MULTI_BLOCK_EXPERT_GROUPING_THREADS);
        if blocks > MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS {
            MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS
        } else {
            blocks
        }
    }

    pub(crate) fn validate(&self) -> Result<(), RoutedExpertsKernelsError> {
        let &Self {
            token_experts,
            routing,
            token_count,
            grouped_row_token_indices,
            assignment_grouped_row_indices,
            block_histograms,
            expert_tiles,
        } = self;
        let assignment_count = token_count.saturating_mul(routing.experts_per_token);
        let assignment_byte_count =
            checked_region_byte_count(&[assignment_count.get()], size_of::<u32>());
        let block_histogram_byte_count = checked_region_byte_count(
            &[self.block_count(), routing.expert_count.get()],
            size_of::<u32>(),
        );

        routing.validate().and_then(|()| {
            [
                BufferArgumentRequiredBytes {
                    argument: RoutedExpertsBufferArgument::GroupExpertAssignmentsTokenExperts,
                    allocation: token_experts,
                    required_byte_count: assignment_byte_count,
                },
                BufferArgumentRequiredBytes {
                    argument: RoutedExpertsBufferArgument::GroupExpertAssignmentsGroupedRowTokenIndices,
                    allocation: grouped_row_token_indices,
                    required_byte_count: assignment_byte_count,
                },
                BufferArgumentRequiredBytes {
                    argument:
                        RoutedExpertsBufferArgument::GroupExpertAssignmentsAssignmentGroupedRowIndices,
                    allocation: assignment_grouped_row_indices,
                    required_byte_count: assignment_byte_count,
                },
                BufferArgumentRequiredBytes {
                    argument: RoutedExpertsBufferArgument::GroupExpertAssignmentsBlockHistograms,
                    allocation: block_histograms,
                    required_byte_count: block_histogram_byte_count,
                },
            ]
            .into_iter()
            .chain(expert_tiles.requirements(
                routing.max_tile_count(assignment_count),
                [
                    RoutedExpertsBufferArgument::GroupExpertAssignmentsTileExperts,
                    RoutedExpertsBufferArgument::GroupExpertAssignmentsTileFirstRows,
                    RoutedExpertsBufferArgument::GroupExpertAssignmentsTileRowCounts,
                    RoutedExpertsBufferArgument::GroupExpertAssignmentsTileCount,
                ],
            ))
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
            .map_err(RoutedExpertsKernelsError::BufferArgumentRejected)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

    use super::GroupExpertAssignments;
    use crate::constants::MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS;
    use crate::expert_routing::ExpertRouting;
    use crate::expert_tiles::ExpertTiles;

    #[test]
    fn block_count_scales_and_clamps_to_multi_block_limit() {
        let empty = CudaDeviceRegion {
            device_pointer: 0,
            byte_count: 0,
        };
        let make = |tokens: u32| GroupExpertAssignments {
            token_experts: empty,
            routing: ExpertRouting {
                expert_count: NonZeroU32::new(256).unwrap(),
                experts_per_token: NonZeroU32::new(8).unwrap(),
            },
            token_count: NonZeroU32::new(tokens).unwrap(),
            grouped_row_token_indices: empty,
            assignment_grouped_row_indices: empty,
            block_histograms: empty,
            expert_tiles: ExpertTiles {
                experts: empty,
                first_rows: empty,
                row_counts: empty,
                count: empty,
            },
        };

        assert_eq!(make(64).block_count(), 1);
        assert_eq!(make(65).block_count(), 2);
        assert_eq!(
            make(2_048).block_count(),
            MULTI_BLOCK_EXPERT_GROUPING_MAX_BLOCKS
        );
    }
}
