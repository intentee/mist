use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::gated_delta_rule_heads::GatedDeltaRuleHeads;
use crate::gated_delta_rule_kernel::GatedDeltaRuleKernel;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GatedDeltaRuleLaunch {
    GatedDeltaRuleHeads(GatedDeltaRuleHeads),
    GatedDeltaRuleHeadsF16State(GatedDeltaRuleHeads),
}

impl GatedDeltaRuleLaunch {
    #[must_use]
    pub const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::GatedDeltaRuleHeads(arguments) | Self::GatedDeltaRuleHeadsF16State(arguments) => {
                arguments.fixed_launch_shape()
            }
        }
    }

    #[must_use]
    pub fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<GatedDeltaRuleKernel> {
        match self {
            Self::GatedDeltaRuleHeads(arguments) => fixed_shape
                .planned_launch(arguments.kernel(), arguments.sequences.sequence_count.get()),
            Self::GatedDeltaRuleHeadsF16State(arguments) => fixed_shape.planned_launch(
                arguments.f16_kernel(),
                arguments.sequences.sequence_count.get(),
            ),
        }
    }

    /// # Errors
    ///
    /// Returns the [`GatedDeltaRuleKernelsError`] of a head shape the kernels cannot stage, of value heads not grouped by query-key heads, of tiles past the grid limit, or of buffers too small for the launch.
    pub fn validate(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        match self {
            Self::GatedDeltaRuleHeads(arguments) | Self::GatedDeltaRuleHeadsF16State(arguments) => {
                arguments.validate()
            }
        }
    }
}
