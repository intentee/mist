use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;

use crate::combine_expert_outputs::CombineExpertOutputs;
use crate::group_expert_assignments::GroupExpertAssignments;
use crate::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use crate::route_tokens::RouteTokens;
use crate::routed_experts_kernel::RoutedExpertsKernel;
use crate::routed_experts_kernels_error::RoutedExpertsKernelsError;
use crate::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoutedExpertsLaunch<TCount = NonZeroU32> {
    CombineExpertOutputs(CombineExpertOutputs<TCount>),
    GroupExpertAssignments(GroupExpertAssignments<TCount>),
    Nvfp4ExpertLinearRows(Nvfp4ExpertLinearRows<TCount>),
    RouteTokens(RouteTokens<TCount>),
    SwigluAndQuantizeNvfp4GroupedRows(SwigluAndQuantizeNvfp4GroupedRows<TCount>),
}

impl<TCount: CountExpression> RoutedExpertsLaunch<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> RoutedExpertsLaunch {
        match self {
            Self::CombineExpertOutputs(arguments) => {
                RoutedExpertsLaunch::CombineExpertOutputs(arguments.resolve(counts))
            }
            Self::GroupExpertAssignments(arguments) => {
                RoutedExpertsLaunch::GroupExpertAssignments(arguments.resolve(counts))
            }
            Self::Nvfp4ExpertLinearRows(arguments) => {
                RoutedExpertsLaunch::Nvfp4ExpertLinearRows(arguments.resolve(counts))
            }
            Self::RouteTokens(arguments) => {
                RoutedExpertsLaunch::RouteTokens(arguments.resolve(counts))
            }
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => {
                RoutedExpertsLaunch::SwigluAndQuantizeNvfp4GroupedRows(arguments.resolve(counts))
            }
        }
    }
}

impl RoutedExpertsLaunch {
    #[must_use]
    pub const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::CombineExpertOutputs(CombineExpertOutputs { column_count, .. }) => {
                FixedLaunchShape::block_per_row(*column_count)
            }
            Self::GroupExpertAssignments(_) => FixedLaunchShape::elementwise(),
            Self::Nvfp4ExpertLinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::RouteTokens(_) => FixedLaunchShape::single_warp_blocks(),
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => arguments.fixed_launch_shape(),
        }
    }

    #[must_use]
    pub const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<RoutedExpertsKernel> {
        match self {
            Self::CombineExpertOutputs(CombineExpertOutputs { token_count, .. }) => fixed_shape
                .planned_launch(RoutedExpertsKernel::CombineExpertOutputs, token_count.get()),
            Self::GroupExpertAssignments(_) => {
                fixed_shape.planned_launch(RoutedExpertsKernel::GroupExpertAssignments, 1)
            }
            Self::Nvfp4ExpertLinearRows(arguments) => arguments.planned_launch(fixed_shape),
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
            Self::Nvfp4ExpertLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::RouteTokens(arguments) => arguments.validate(),
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => arguments.validate(),
        }
    }
}

impl<TCount> WithoutBuffers for RoutedExpertsLaunch<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::CombineExpertOutputs(arguments) => {
                Self::CombineExpertOutputs(arguments.without_buffers())
            }
            Self::GroupExpertAssignments(arguments) => {
                Self::GroupExpertAssignments(arguments.without_buffers())
            }
            Self::Nvfp4ExpertLinearRows(arguments) => {
                Self::Nvfp4ExpertLinearRows(arguments.without_buffers())
            }
            Self::RouteTokens(arguments) => Self::RouteTokens(arguments.without_buffers()),
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => {
                Self::SwigluAndQuantizeNvfp4GroupedRows(arguments.without_buffers())
            }
        }
    }
}
