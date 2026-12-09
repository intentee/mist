use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::routed_experts_buffer_argument::RoutedExpertsBufferArgument;
use crate::routed_experts_kernels_error::RoutedExpertsKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CombineExpertOutputs<TCount = NonZeroU32> {
    pub token_expert_routing_weights: CudaDeviceRegion,
    pub assignment_grouped_row_indices: CudaDeviceRegion,
    pub expert_output_rows: CudaDeviceRegion,
    pub experts_per_token: NonZeroU32,
    pub column_count: NonZeroU32,
    pub token_count: TCount,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> CombineExpertOutputs<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> CombineExpertOutputs {
        let Self {
            token_expert_routing_weights,
            assignment_grouped_row_indices,
            expert_output_rows,
            experts_per_token,
            column_count,
            token_count,
            output_rows,
        } = self;

        CombineExpertOutputs {
            token_expert_routing_weights,
            assignment_grouped_row_indices,
            expert_output_rows,
            experts_per_token,
            column_count,
            token_count: token_count.resolve(counts),
            output_rows,
        }
    }
}

impl CombineExpertOutputs {
    pub(crate) fn validate(&self) -> Result<(), RoutedExpertsKernelsError> {
        let &Self {
            token_expert_routing_weights,
            assignment_grouped_row_indices,
            expert_output_rows,
            experts_per_token,
            column_count,
            token_count,
            output_rows,
        } = self;
        let [experts_per_token, column_count, token_count] = [
            experts_per_token.get(),
            column_count.get(),
            token_count.get(),
        ];

        [
            BufferArgumentRequiredBytes {
                argument:
                    RoutedExpertsBufferArgument::CombineExpertOutputsTokenExpertRoutingWeights,
                allocation: token_expert_routing_weights,
                required_byte_count: checked_region_byte_count(
                    &[token_count, experts_per_token],
                    size_of::<f32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument:
                    RoutedExpertsBufferArgument::CombineExpertOutputsAssignmentGroupedRowIndices,
                allocation: assignment_grouped_row_indices,
                required_byte_count: checked_region_byte_count(
                    &[token_count, experts_per_token],
                    size_of::<u32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::CombineExpertOutputsExpertOutputRows,
                allocation: expert_output_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count, experts_per_token, column_count],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: RoutedExpertsBufferArgument::CombineExpertOutputsOutputRows,
                allocation: output_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count, column_count],
                    size_of::<u16>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(RoutedExpertsKernelsError::BufferArgumentRejected)
    }
}

impl<TCount> WithoutBuffers for CombineExpertOutputs<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            token_expert_routing_weights: self.token_expert_routing_weights.without_buffers(),
            assignment_grouped_row_indices: self.assignment_grouped_row_indices.without_buffers(),
            expert_output_rows: self.expert_output_rows.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}
