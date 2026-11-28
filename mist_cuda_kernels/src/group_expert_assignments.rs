use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::expert_routing::ExpertRouting;
use crate::expert_tiles::ExpertTiles;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct GroupExpertAssignments<TCount = NonZeroU32> {
    pub token_experts: CudaDeviceRegion,
    pub routing: ExpertRouting,
    pub token_count: TCount,
    pub assignment_tokens: CudaDeviceRegion,
    pub assignment_rows: CudaDeviceRegion,
    pub expert_tiles: ExpertTiles,
}

impl<TCount: CountExpression> GroupExpertAssignments<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> GroupExpertAssignments {
        let Self {
            token_experts,
            routing,
            token_count,
            assignment_tokens,
            assignment_rows,
            expert_tiles,
        } = self;

        GroupExpertAssignments {
            token_experts,
            routing,
            token_count: token_count.resolve(counts),
            assignment_tokens,
            assignment_rows,
            expert_tiles,
        }
    }
}

impl GroupExpertAssignments {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            token_experts,
            routing,
            token_count,
            assignment_tokens,
            assignment_rows,
            expert_tiles,
        } = self;
        let assignment_count = token_count.saturating_mul(routing.experts_per_token);
        let assignment_byte_count =
            checked_region_byte_count(&[assignment_count.get()], size_of::<u32>());

        routing.validate().and_then(|()| {
            [
                BufferRequirement {
                    argument: KernelBufferArgument::GroupExpertAssignmentsTokenExperts,
                    allocation: token_experts,
                    required_byte_count: assignment_byte_count,
                },
                BufferRequirement {
                    argument: KernelBufferArgument::GroupExpertAssignmentsAssignmentTokens,
                    allocation: assignment_tokens,
                    required_byte_count: assignment_byte_count,
                },
                BufferRequirement {
                    argument: KernelBufferArgument::GroupExpertAssignmentsAssignmentRows,
                    allocation: assignment_rows,
                    required_byte_count: assignment_byte_count,
                },
            ]
            .into_iter()
            .chain(expert_tiles.requirements(
                routing.tile_capacity(assignment_count),
                [
                    KernelBufferArgument::GroupExpertAssignmentsTileExperts,
                    KernelBufferArgument::GroupExpertAssignmentsTileFirstRows,
                    KernelBufferArgument::GroupExpertAssignmentsTileRowCounts,
                    KernelBufferArgument::GroupExpertAssignmentsTileCount,
                ],
            ))
            .try_for_each(BufferRequirement::ensure_satisfied)
        })
    }
}
