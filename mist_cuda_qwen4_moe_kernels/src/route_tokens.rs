use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::grid_and_block_dimensions::GridAndBlockDimensions;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::QWEN4_MOE_MAX_EXPERTS;
use crate::constants::QWEN4_MOE_MAX_EXPERTS_PER_TOKEN;
use crate::qwen4_moe_buffer_argument::Qwen4MoeBufferArgument;
use crate::qwen4_moe_kernel::Qwen4MoeKernel;
use crate::qwen4_moe_kernels_error::Qwen4MoeKernelsError;

/// Arguments for `qwen4_route_tokens`: deterministic top-K softmax routing over routed experts plus `sigmoid(shared_expert_gate)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RouteTokens {
    pub router_logits: CudaDeviceRegion,
    pub shared_expert_gate_logits: CudaDeviceRegion,
    pub expert_count: NonZeroU32,
    pub experts_per_token: NonZeroU32,
    pub token_count: NonZeroU32,
    pub token_experts: CudaDeviceRegion,
    pub token_expert_routing_weights: CudaDeviceRegion,
    pub shared_expert_gate_scales: CudaDeviceRegion,
}

impl RouteTokens {
    pub(crate) const fn planned_launch(&self) -> PlannedKernelLaunch<Qwen4MoeKernel> {
        PlannedKernelLaunch {
            kernel: Qwen4MoeKernel::RouteTokens,
            shape: GridAndBlockDimensions {
                block_count_x: self.token_count.get(),
                block_count_y: 1,
                threads_per_block: THREADS_PER_WARP,
            },
        }
    }

    pub(crate) fn validate(&self) -> Result<(), Qwen4MoeKernelsError> {
        let &Self {
            router_logits,
            shared_expert_gate_logits,
            expert_count,
            experts_per_token,
            token_count,
            token_experts,
            token_expert_routing_weights,
            shared_expert_gate_scales,
        } = self;

        if expert_count.get() > QWEN4_MOE_MAX_EXPERTS
            || experts_per_token.get() > QWEN4_MOE_MAX_EXPERTS_PER_TOKEN
            || experts_per_token.get() > expert_count.get()
        {
            return Err(Qwen4MoeKernelsError::RoutingGeometryUnsupported {
                reason: "expert_count or experts_per_token outside kernel bounds",
            });
        }

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::RouteRouterLogits,
                allocation: router_logits,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), expert_count.get()],
                    size_of::<f32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::RouteSharedExpertGateLogits,
                allocation: shared_expert_gate_logits,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get()],
                    size_of::<f32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::RouteTokenExperts,
                allocation: token_experts,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), experts_per_token.get()],
                    size_of::<u32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::RouteTokenExpertRoutingWeights,
                allocation: token_expert_routing_weights,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), experts_per_token.get()],
                    size_of::<f32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4MoeBufferArgument::RouteSharedExpertGateScales,
                allocation: shared_expert_gate_scales,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get()],
                    size_of::<f32>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4MoeKernelsError::BufferArgumentRejected)
    }
}
