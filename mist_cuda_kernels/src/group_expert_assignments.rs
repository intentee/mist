use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::cuda_kernels_error::CudaKernelsError;
use crate::expert_routing::ExpertRouting;
use crate::expert_tiles::ExpertTiles;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GroupExpertAssignments<TCount = NonZeroU32> {
    pub token_experts: CudaDeviceRegion,
    pub routing: ExpertRouting,
    pub token_count: TCount,
    pub grouped_row_token_indices: CudaDeviceRegion,
    pub assignment_grouped_row_indices: CudaDeviceRegion,
    pub expert_tiles: ExpertTiles,
}

impl<TCount: CountExpression> GroupExpertAssignments<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> GroupExpertAssignments {
        let Self {
            token_experts,
            routing,
            token_count,
            grouped_row_token_indices,
            assignment_grouped_row_indices,
            expert_tiles,
        } = self;

        GroupExpertAssignments {
            token_experts,
            routing,
            token_count: token_count.resolve(counts),
            grouped_row_token_indices,
            assignment_grouped_row_indices,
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
            grouped_row_token_indices,
            assignment_grouped_row_indices,
            expert_tiles,
        } = self;
        let assignment_count = token_count.saturating_mul(routing.experts_per_token);
        let assignment_byte_count =
            checked_region_byte_count(&[assignment_count.get()], size_of::<u32>());

        routing.validate().and_then(|()| {
            [
                BufferArgumentRequiredBytes {
                    argument: KernelBufferArgument::GroupExpertAssignmentsTokenExperts,
                    allocation: token_experts,
                    required_byte_count: assignment_byte_count,
                },
                BufferArgumentRequiredBytes {
                    argument: KernelBufferArgument::GroupExpertAssignmentsGroupedRowTokenIndices,
                    allocation: grouped_row_token_indices,
                    required_byte_count: assignment_byte_count,
                },
                BufferArgumentRequiredBytes {
                    argument:
                        KernelBufferArgument::GroupExpertAssignmentsAssignmentGroupedRowIndices,
                    allocation: assignment_grouped_row_indices,
                    required_byte_count: assignment_byte_count,
                },
            ]
            .into_iter()
            .chain(expert_tiles.requirements(
                routing.max_tile_count(assignment_count),
                [
                    KernelBufferArgument::GroupExpertAssignmentsTileExperts,
                    KernelBufferArgument::GroupExpertAssignmentsTileFirstRows,
                    KernelBufferArgument::GroupExpertAssignmentsTileRowCounts,
                    KernelBufferArgument::GroupExpertAssignmentsTileCount,
                ],
            ))
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
            .map_err(CudaKernelsError::BufferArgumentRejected)
        })
    }
}

impl<TCount> WithoutBuffers for GroupExpertAssignments<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            token_experts: self.token_experts.without_buffers(),
            grouped_row_token_indices: self.grouped_row_token_indices.without_buffers(),
            assignment_grouped_row_indices: self.assignment_grouped_row_indices.without_buffers(),
            expert_tiles: self.expert_tiles.without_buffers(),
            ..self
        }
    }
}
