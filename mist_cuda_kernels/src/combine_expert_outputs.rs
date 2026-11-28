use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::token_row_columns::TokenRowColumns;

#[derive(Clone, Copy, Debug)]
pub struct CombineExpertOutputs<TCount = NonZeroU32> {
    pub token_expert_routing_weights: CudaDeviceRegion,
    pub assignment_grouped_row_indices: CudaDeviceRegion,
    pub expert_output_rows: CudaDeviceRegion,
    pub shared_expert_output_rows: CudaDeviceRegion,
    pub shared_expert_gate_logits: TokenRowColumns,
    pub experts_per_token: NonZeroU32,
    pub column_count: NonZeroU32,
    pub token_count: TCount,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> CombineExpertOutputs<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> CombineExpertOutputs {
        let Self {
            token_expert_routing_weights,
            assignment_grouped_row_indices,
            expert_output_rows,
            shared_expert_output_rows,
            shared_expert_gate_logits,
            experts_per_token,
            column_count,
            token_count,
            output_rows,
        } = self;

        CombineExpertOutputs {
            token_expert_routing_weights,
            assignment_grouped_row_indices,
            expert_output_rows,
            shared_expert_output_rows,
            shared_expert_gate_logits,
            experts_per_token,
            column_count,
            token_count: token_count.resolve(counts),
            output_rows,
        }
    }
}

impl CombineExpertOutputs {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            token_expert_routing_weights,
            assignment_grouped_row_indices,
            expert_output_rows,
            shared_expert_output_rows,
            shared_expert_gate_logits,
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

        shared_expert_gate_logits
            .ensure_holds(
                KernelBufferArgument::CombineExpertOutputsSharedExpertGateLogits,
                self.token_count,
                1,
                size_of::<f32>(),
            )
            .and_then(|()| {
                [
                    BufferRequirement {
                        argument:
                            KernelBufferArgument::CombineExpertOutputsTokenExpertRoutingWeights,
                        allocation: token_expert_routing_weights,
                        required_byte_count: checked_region_byte_count(
                            &[token_count, experts_per_token],
                            size_of::<f32>(),
                        ),
                    },
                    BufferRequirement {
                        argument:
                            KernelBufferArgument::CombineExpertOutputsAssignmentGroupedRowIndices,
                        allocation: assignment_grouped_row_indices,
                        required_byte_count: checked_region_byte_count(
                            &[token_count, experts_per_token],
                            size_of::<u32>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CombineExpertOutputsExpertOutputRows,
                        allocation: expert_output_rows,
                        required_byte_count: checked_region_byte_count(
                            &[token_count, experts_per_token, column_count],
                            size_of::<u16>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CombineExpertOutputsSharedExpertOutputRows,
                        allocation: shared_expert_output_rows,
                        required_byte_count: checked_region_byte_count(
                            &[token_count, column_count],
                            size_of::<u16>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CombineExpertOutputsOutputRows,
                        allocation: output_rows,
                        required_byte_count: checked_region_byte_count(
                            &[token_count, column_count],
                            size_of::<u16>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(BufferRequirement::ensure_satisfied)
            })
    }
}
