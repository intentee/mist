use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::add_gated_shared_expert::AddGatedSharedExpert;
use crate::bf16_expert_linear_gathering_rows::Bf16ExpertLinearGatheringRows;
use crate::bf16_expert_linear_grouped_rows::Bf16ExpertLinearGroupedRows;
use crate::qwen4_moe_kernel::Qwen4MoeKernel;
use crate::qwen4_moe_kernels_error::Qwen4MoeKernelsError;
use crate::route_tokens_with_shared_gate::RouteTokensWithSharedGate;

/// Typed launch descriptor for Qwen4 mixture-of-experts CUDA kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4MoeLaunch {
    AddGatedSharedExpert(AddGatedSharedExpert),
    Bf16ExpertLinearGatheringRows(Bf16ExpertLinearGatheringRows),
    Bf16ExpertLinearGroupedRows(Bf16ExpertLinearGroupedRows),
    RouteTokensWithSharedGate(RouteTokensWithSharedGate),
}

impl Qwen4MoeLaunch {
    pub(crate) const fn planned_launch(&self) -> PlannedKernelLaunch<Qwen4MoeKernel> {
        match self {
            Self::AddGatedSharedExpert(args) => args.planned_launch(),
            Self::Bf16ExpertLinearGatheringRows(args) => args.planned_launch(),
            Self::Bf16ExpertLinearGroupedRows(args) => args.planned_launch(),
            Self::RouteTokensWithSharedGate(args) => args.planned_launch(),
        }
    }

    pub(crate) fn validate(&self) -> Result<(), Qwen4MoeKernelsError> {
        match self {
            Self::AddGatedSharedExpert(args) => args.validate(),
            Self::Bf16ExpertLinearGatheringRows(args) => args.validate(),
            Self::Bf16ExpertLinearGroupedRows(args) => args.validate(),
            Self::RouteTokensWithSharedGate(args) => args.validate(),
        }
    }
}
