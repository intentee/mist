use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;

use crate::affine_rows::AffineRows;
use crate::combine_expert_outputs::CombineExpertOutputs;
use crate::constants::F32_AFFINE_ROWS_KERNEL;
use crate::constants::F32_WEIGHT_LOGIT_ROWS_KERNEL;
use crate::constants::LINEAR_ROWS_KERNEL;
use crate::constants::ROUTER_LOGIT_ROWS_KERNEL;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::gated_delta_rule_heads::GatedDeltaRuleHeads;
use crate::group_expert_assignments::GroupExpertAssignments;
use crate::linear_rows::LinearRows;
use crate::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use crate::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use crate::projection_launch_shape::ProjectionLaunchShape;
use crate::route_tokens::RouteTokens;
use crate::split_output_linear_rows::SplitOutputLinearRows;
use crate::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnsplitKernelLaunch<TCount = NonZeroU32> {
    CombineExpertOutputs(CombineExpertOutputs<TCount>),
    F32AffineRows(AffineRows<TCount>),
    F32WeightLogitRows(LinearRows<TCount>),
    PairedFp8E4m3AndBf16Projections(PairedFp8E4m3AndBf16Projections<TCount>),
    Fp8E4m3LinearRows(Fp8E4m3LinearRows<TCount>),
    Fp8E4m3SplitOutputLinearRows(Fp8E4m3SplitOutputLinearRows<TCount>),
    GatedDeltaRuleHeads(GatedDeltaRuleHeads<TCount>),
    GroupExpertAssignments(GroupExpertAssignments<TCount>),
    LinearRows(LinearRows<TCount>),
    LogitRows(LinearRows<TCount>),
    LowRankUpdatedLinearRows(LowRankUpdatedLinearRows<TCount>),
    Nvfp4ExpertLinearRows(Nvfp4ExpertLinearRows<TCount>),
    Nvfp4LinearRows(Nvfp4LinearRows<TCount>),
    SwigluAndQuantizeNvfp4GroupedRows(SwigluAndQuantizeNvfp4GroupedRows<TCount>),
    SplitOutputLinearRows(SplitOutputLinearRows<TCount>),
    RouteTokens(RouteTokens<TCount>),
}

impl<TCount: CountExpression> UnsplitKernelLaunch<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> UnsplitKernelLaunch {
        match self {
            Self::CombineExpertOutputs(arguments) => {
                UnsplitKernelLaunch::CombineExpertOutputs(arguments.resolve(counts))
            }
            Self::F32AffineRows(arguments) => {
                UnsplitKernelLaunch::F32AffineRows(arguments.resolve(counts))
            }
            Self::F32WeightLogitRows(arguments) => {
                UnsplitKernelLaunch::F32WeightLogitRows(arguments.resolve(counts))
            }
            Self::Fp8E4m3LinearRows(arguments) => {
                UnsplitKernelLaunch::Fp8E4m3LinearRows(arguments.resolve(counts))
            }
            Self::Fp8E4m3SplitOutputLinearRows(arguments) => {
                UnsplitKernelLaunch::Fp8E4m3SplitOutputLinearRows(arguments.resolve(counts))
            }
            Self::PairedFp8E4m3AndBf16Projections(arguments) => {
                UnsplitKernelLaunch::PairedFp8E4m3AndBf16Projections(arguments.resolve(counts))
            }
            Self::GatedDeltaRuleHeads(arguments) => {
                UnsplitKernelLaunch::GatedDeltaRuleHeads(arguments.resolve(counts))
            }
            Self::GroupExpertAssignments(arguments) => {
                UnsplitKernelLaunch::GroupExpertAssignments(arguments.resolve(counts))
            }
            Self::LinearRows(arguments) => {
                UnsplitKernelLaunch::LinearRows(arguments.resolve(counts))
            }
            Self::LogitRows(arguments) => UnsplitKernelLaunch::LogitRows(arguments.resolve(counts)),
            Self::LowRankUpdatedLinearRows(arguments) => {
                UnsplitKernelLaunch::LowRankUpdatedLinearRows(arguments.resolve(counts))
            }
            Self::Nvfp4ExpertLinearRows(arguments) => {
                UnsplitKernelLaunch::Nvfp4ExpertLinearRows(arguments.resolve(counts))
            }
            Self::Nvfp4LinearRows(arguments) => {
                UnsplitKernelLaunch::Nvfp4LinearRows(arguments.resolve(counts))
            }
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => {
                UnsplitKernelLaunch::SwigluAndQuantizeNvfp4GroupedRows(arguments.resolve(counts))
            }
            Self::SplitOutputLinearRows(arguments) => {
                UnsplitKernelLaunch::SplitOutputLinearRows(arguments.resolve(counts))
            }
            Self::RouteTokens(arguments) => {
                UnsplitKernelLaunch::RouteTokens(arguments.resolve(counts))
            }
        }
    }
}

impl UnsplitKernelLaunch {
    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::RouteTokens(_) => FixedLaunchShape::single_warp_blocks(),
            Self::GroupExpertAssignments(_) => FixedLaunchShape::elementwise(),
            Self::Nvfp4ExpertLinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => arguments.fixed_launch_shape(),
            Self::LogitRows(projection) => projection.fixed_launch_shape(ROUTER_LOGIT_ROWS_KERNEL),
            Self::F32AffineRows(AffineRows { projection, .. }) => {
                projection.fixed_launch_shape(F32_AFFINE_ROWS_KERNEL)
            }
            Self::F32WeightLogitRows(projection) => {
                projection.fixed_launch_shape(F32_WEIGHT_LOGIT_ROWS_KERNEL)
            }
            Self::LinearRows(projection) => projection.fixed_launch_shape(LINEAR_ROWS_KERNEL),
            Self::LowRankUpdatedLinearRows(arguments) => {
                ProjectionLaunchShape::rows_kernel_fixed_launch_shape(
                    arguments.linear_rows.output_column_count,
                    arguments.row_tiling(),
                )
            }
            Self::Nvfp4LinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::Fp8E4m3LinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::Fp8E4m3SplitOutputLinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::PairedFp8E4m3AndBf16Projections(arguments) => arguments.fixed_launch_shape(),
            Self::GatedDeltaRuleHeads(arguments) => arguments.fixed_launch_shape(),
            Self::CombineExpertOutputs(CombineExpertOutputs { column_count, .. }) => {
                FixedLaunchShape::block_per_row(*column_count)
            }
            Self::SplitOutputLinearRows(arguments) => arguments.fixed_launch_shape(),
        }
    }

    pub(crate) fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<CudaKernel> {
        match self {
            Self::CombineExpertOutputs(CombineExpertOutputs { token_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::CombineExpertOutputs, token_count.get())
            }
            Self::GroupExpertAssignments(_) => {
                fixed_shape.planned_launch(CudaKernel::GroupExpertAssignments, 1)
            }
            Self::LogitRows(projection) => {
                projection.planned_launch(ROUTER_LOGIT_ROWS_KERNEL, fixed_shape)
            }
            Self::Nvfp4ExpertLinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::RouteTokens(RouteTokens { token_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::RouteTokens, token_count.get())
            }
            Self::F32AffineRows(AffineRows { projection, .. }) => {
                projection.planned_launch(F32_AFFINE_ROWS_KERNEL, fixed_shape)
            }
            Self::F32WeightLogitRows(projection) => {
                projection.planned_launch(F32_WEIGHT_LOGIT_ROWS_KERNEL, fixed_shape)
            }
            Self::Fp8E4m3LinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::Fp8E4m3SplitOutputLinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::PairedFp8E4m3AndBf16Projections(arguments) => {
                arguments.planned_launch(fixed_shape)
            }
            Self::GatedDeltaRuleHeads(arguments) => fixed_shape
                .planned_launch(arguments.kernel(), arguments.sequences.sequence_count.get()),
            Self::LinearRows(projection) => {
                projection.planned_launch(LINEAR_ROWS_KERNEL, fixed_shape)
            }
            Self::LowRankUpdatedLinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::Nvfp4LinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => {
                arguments.planned_launch(fixed_shape)
            }
            Self::SplitOutputLinearRows(arguments) => arguments.planned_launch(fixed_shape),
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of arguments the kernel cannot be launched with.
    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        match self {
            Self::CombineExpertOutputs(arguments) => arguments.validate(),
            Self::GroupExpertAssignments(arguments) => arguments.validate(),
            Self::LogitRows(arguments) => {
                arguments.validate_projection(ROUTER_LOGIT_ROWS_KERNEL, fixed_shape)
            }
            Self::Nvfp4ExpertLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::RouteTokens(arguments) => arguments.validate(),
            Self::F32AffineRows(arguments) => arguments.validate(fixed_shape),
            Self::F32WeightLogitRows(arguments) => {
                arguments.validate_f32_weight_logit_rows(fixed_shape)
            }
            Self::Fp8E4m3LinearRows(arguments) => arguments.validate(fixed_shape),
            Self::Fp8E4m3SplitOutputLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::PairedFp8E4m3AndBf16Projections(arguments) => arguments.validate(fixed_shape),
            Self::GatedDeltaRuleHeads(arguments) => arguments.validate(),
            Self::LinearRows(arguments) => arguments.validate_linear_rows(fixed_shape),
            Self::LowRankUpdatedLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::Nvfp4LinearRows(arguments) => arguments.validate(fixed_shape),
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => arguments.validate(),
            Self::SplitOutputLinearRows(arguments) => arguments.validate(fixed_shape),
        }
    }
}

impl<TCount> WithoutBuffers for UnsplitKernelLaunch<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::CombineExpertOutputs(combine_expert_outputs) => {
                Self::CombineExpertOutputs(combine_expert_outputs.without_buffers())
            }
            Self::F32AffineRows(f32_affine_rows) => {
                Self::F32AffineRows(f32_affine_rows.without_buffers())
            }
            Self::F32WeightLogitRows(f32_weight_logit_rows) => {
                Self::F32WeightLogitRows(f32_weight_logit_rows.without_buffers())
            }
            Self::PairedFp8E4m3AndBf16Projections(paired_fp8_e4m3_and_bf16_projections) => {
                Self::PairedFp8E4m3AndBf16Projections(
                    paired_fp8_e4m3_and_bf16_projections.without_buffers(),
                )
            }
            Self::Fp8E4m3LinearRows(fp8_e4m3_linear_rows) => {
                Self::Fp8E4m3LinearRows(fp8_e4m3_linear_rows.without_buffers())
            }
            Self::Fp8E4m3SplitOutputLinearRows(fp8_e4m3_split_output_linear_rows) => {
                Self::Fp8E4m3SplitOutputLinearRows(
                    fp8_e4m3_split_output_linear_rows.without_buffers(),
                )
            }
            Self::GatedDeltaRuleHeads(gated_delta_rule_heads) => {
                Self::GatedDeltaRuleHeads(gated_delta_rule_heads.without_buffers())
            }
            Self::GroupExpertAssignments(group_expert_assignments) => {
                Self::GroupExpertAssignments(group_expert_assignments.without_buffers())
            }
            Self::LinearRows(linear_rows) => Self::LinearRows(linear_rows.without_buffers()),
            Self::LogitRows(logit_rows) => Self::LogitRows(logit_rows.without_buffers()),
            Self::LowRankUpdatedLinearRows(low_rank_updated_linear_rows) => {
                Self::LowRankUpdatedLinearRows(low_rank_updated_linear_rows.without_buffers())
            }
            Self::Nvfp4ExpertLinearRows(nvfp4_expert_linear_rows) => {
                Self::Nvfp4ExpertLinearRows(nvfp4_expert_linear_rows.without_buffers())
            }
            Self::Nvfp4LinearRows(nvfp4_linear_rows) => {
                Self::Nvfp4LinearRows(nvfp4_linear_rows.without_buffers())
            }
            Self::SwigluAndQuantizeNvfp4GroupedRows(swiglu_and_quantize_nvfp4_grouped_rows) => {
                Self::SwigluAndQuantizeNvfp4GroupedRows(
                    swiglu_and_quantize_nvfp4_grouped_rows.without_buffers(),
                )
            }
            Self::SplitOutputLinearRows(split_output_linear_rows) => {
                Self::SplitOutputLinearRows(split_output_linear_rows.without_buffers())
            }
            Self::RouteTokens(route_tokens) => Self::RouteTokens(route_tokens.without_buffers()),
        }
    }
}
