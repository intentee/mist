use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;

use crate::expert_routing::ExpertRouting;
use crate::routed_experts_buffer_argument::RoutedExpertsBufferArgument;
use crate::routed_experts_kernels_error::RoutedExpertsKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RouteTokens<TCount = NonZeroU32> {
    pub router_logits: TokenRowColumns,
    pub shared_expert_gate_logits: TokenRowColumns,
    pub routing: ExpertRouting,
    pub token_count: TCount,
    pub token_experts: CudaDeviceRegion,
    pub token_expert_routing_weights: CudaDeviceRegion,
}

impl<TCount: CountExpression> RouteTokens<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> RouteTokens {
        let Self {
            router_logits,
            shared_expert_gate_logits,
            routing,
            token_count,
            token_experts,
            token_expert_routing_weights,
        } = self;

        RouteTokens {
            router_logits,
            shared_expert_gate_logits,
            routing,
            token_count: token_count.resolve(counts),
            token_experts,
            token_expert_routing_weights,
        }
    }
}

impl RouteTokens {
    pub(crate) fn validate(&self) -> Result<(), RoutedExpertsKernelsError> {
        let &Self {
            router_logits,
            shared_expert_gate_logits,
            routing,
            token_count,
            token_experts,
            token_expert_routing_weights,
        } = self;
        let routing_with_shared_expert = routing.with_shared_expert();
        let assignment_count = checked_region_byte_count(
            &[
                token_count.get(),
                routing_with_shared_expert.experts_per_token.get(),
            ],
            1,
        );

        routing
            .validate()
            .and_then(|()| routing_with_shared_expert.validate())
            .and_then(|()| {
                router_logits
                    .ensure_holds(
                        RoutedExpertsBufferArgument::RouteTokensRouterLogits,
                        token_count,
                        u64::from(routing.expert_count.get()),
                        size_of::<f32>(),
                    )
                    .map_err(RoutedExpertsKernelsError::BufferArgumentRejected)
            })
            .and_then(|()| {
                shared_expert_gate_logits
                    .ensure_holds(
                        RoutedExpertsBufferArgument::RouteTokensSharedExpertGateLogits,
                        token_count,
                        1,
                        size_of::<f32>(),
                    )
                    .map_err(RoutedExpertsKernelsError::BufferArgumentRejected)
            })
            .and_then(|()| {
                [
                    BufferArgumentRequiredBytes {
                        argument: RoutedExpertsBufferArgument::RouteTokensTokenExperts,
                        allocation: token_experts,
                        required_byte_count: assignment_count
                            .and_then(|count| count.checked_mul(size_of::<u32>())),
                    },
                    BufferArgumentRequiredBytes {
                        argument: RoutedExpertsBufferArgument::RouteTokensTokenExpertRoutingWeights,
                        allocation: token_expert_routing_weights,
                        required_byte_count: assignment_count
                            .and_then(|count| count.checked_mul(size_of::<f32>())),
                    },
                ]
                .into_iter()
                .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
                .map_err(RoutedExpertsKernelsError::BufferArgumentRejected)
            })
    }
}

impl<TCount> WithoutBuffers for RouteTokens<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            router_logits: self.router_logits.without_buffers(),
            shared_expert_gate_logits: self.shared_expert_gate_logits.without_buffers(),
            token_experts: self.token_experts.without_buffers(),
            token_expert_routing_weights: self.token_expert_routing_weights.without_buffers(),
            ..self
        }
    }
}
