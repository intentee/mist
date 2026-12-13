use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::combine_expert_outputs::CombineExpertOutputs;
use crate::group_expert_assignments::GroupExpertAssignments;
use crate::nvfp4_expert_gate_up_swiglu_quantize_rows::Nvfp4ExpertGateUpSwigluQuantizeRows;
use crate::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use crate::route_tokens::RouteTokens;
use crate::routed_experts_kernel::RoutedExpertsKernel;
use crate::routed_experts_kernels_error::RoutedExpertsKernelsError;
use crate::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoutedExpertsLaunch {
    CombineExpertOutputs(CombineExpertOutputs),
    GroupExpertAssignments(GroupExpertAssignments),
    Nvfp4ExpertGateUpSwigluQuantizeRows(Nvfp4ExpertGateUpSwigluQuantizeRows),
    Nvfp4ExpertLinearRows(Nvfp4ExpertLinearRows),
    RouteTokens(RouteTokens),
    SwigluAndQuantizeNvfp4GroupedRows(SwigluAndQuantizeNvfp4GroupedRows),
}

impl RoutedExpertsLaunch {
    #[must_use]
    pub const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::CombineExpertOutputs(CombineExpertOutputs { column_count, .. }) => {
                FixedLaunchShape::block_per_row(*column_count)
            }
            Self::GroupExpertAssignments(_) => FixedLaunchShape::elementwise(),
            Self::Nvfp4ExpertGateUpSwigluQuantizeRows(arguments) => arguments.fixed_launch_shape(),
            Self::Nvfp4ExpertLinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::RouteTokens(_) => FixedLaunchShape::single_warp_blocks(),
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => arguments.fixed_launch_shape(),
        }
    }

    #[must_use]
    pub const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
        multiprocessor_count: NonZeroU32,
    ) -> PlannedKernelLaunch<RoutedExpertsKernel> {
        match self {
            Self::CombineExpertOutputs(CombineExpertOutputs { token_count, .. }) => fixed_shape
                .planned_launch(RoutedExpertsKernel::CombineExpertOutputs, token_count.get()),
            Self::GroupExpertAssignments(arguments) => {
                let block_count = arguments.block_count();
                if block_count == 1 {
                    fixed_shape.planned_launch(RoutedExpertsKernel::GroupExpertAssignments, 1)
                } else {
                    fixed_shape.planned_launch(
                        RoutedExpertsKernel::GroupExpertAssignmentsScatterBlocks,
                        block_count,
                    )
                }
            }
            Self::Nvfp4ExpertGateUpSwigluQuantizeRows(arguments) => {
                arguments.planned_launch(fixed_shape)
            }
            Self::Nvfp4ExpertLinearRows(arguments) => {
                arguments.planned_launch(fixed_shape, multiprocessor_count)
            }
            Self::RouteTokens(RouteTokens { token_count, .. }) => {
                fixed_shape.planned_launch(RoutedExpertsKernel::RouteTokens, token_count.get())
            }
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => {
                arguments.planned_launch(fixed_shape)
            }
        }
    }

    /// # Errors
    ///
    /// Returns the [`RoutedExpertsKernelsError`] of routing past the kernels' limits, of expert projections outside their tile shapes, of accumulator scales not shared by whole column tiles, of rows off vector boundaries, or of buffers too small for the launch.
    pub fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), RoutedExpertsKernelsError> {
        match self {
            Self::CombineExpertOutputs(arguments) => arguments.validate(),
            Self::GroupExpertAssignments(arguments) => arguments.validate(),
            Self::Nvfp4ExpertGateUpSwigluQuantizeRows(arguments) => arguments.validate(fixed_shape),
            Self::Nvfp4ExpertLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::RouteTokens(arguments) => arguments.validate(),
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => arguments.validate(),
        }
    }
}
