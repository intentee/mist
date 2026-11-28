use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::expert_routing::ExpertRouting;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::token_row_columns::TokenRowColumns;

#[derive(Clone, Copy, Debug)]
pub struct RouteTokens<TCount = NonZeroU32> {
    pub router_logits: TokenRowColumns,
    pub routing: ExpertRouting,
    pub token_count: TCount,
    pub token_experts: CudaDeviceRegion,
    pub token_expert_routing_weights: CudaDeviceRegion,
}

impl<TCount: CountExpression> RouteTokens<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> RouteTokens {
        let Self {
            router_logits,
            routing,
            token_count,
            token_experts,
            token_expert_routing_weights,
        } = self;

        RouteTokens {
            router_logits,
            routing,
            token_count: token_count.resolve(counts),
            token_experts,
            token_expert_routing_weights,
        }
    }
}

impl RouteTokens {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            router_logits,
            routing:
                routing @ ExpertRouting {
                    expert_count,
                    experts_per_token,
                },
            token_count,
            token_experts,
            token_expert_routing_weights,
        } = self;
        let [token_count, expert_count, experts_per_token] = [
            token_count.get(),
            expert_count.get(),
            experts_per_token.get(),
        ];

        routing
            .validate()
            .and_then(|()| {
                router_logits.ensure_holds(
                    KernelBufferArgument::RouteTokensRouterLogits,
                    self.token_count,
                    u64::from(expert_count),
                    size_of::<f32>(),
                )
            })
            .and_then(|()| {
                [
                    BufferRequirement {
                        argument: KernelBufferArgument::RouteTokensTokenExperts,
                        allocation: token_experts,
                        required_byte_count: checked_region_byte_count(
                            &[token_count, experts_per_token],
                            size_of::<u32>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::RouteTokensTokenExpertRoutingWeights,
                        allocation: token_expert_routing_weights,
                        required_byte_count: checked_region_byte_count(
                            &[token_count, experts_per_token],
                            size_of::<f32>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(BufferRequirement::ensure_satisfied)
            })
    }
}
