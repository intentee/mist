use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_kernel_buffer_argument_checks::constants::BF16_ELEMENTS_PER_VECTOR_ACCESS;

use crate::add_rms_norm_and_quantize_rows::AddRmsNormAndQuantizeRows;
use crate::add_rms_norm_rows::AddRmsNormRows;
use crate::affine_rows::AffineRows;
use crate::attend_heads::AttendHeads;
use crate::calibration_kernel_launch::CalibrationKernelLaunch;
use crate::combine_expert_outputs::CombineExpertOutputs;
use crate::constants::F32_AFFINE_ROWS_KERNEL;
use crate::constants::F32_WEIGHT_LOGIT_ROWS_KERNEL;
use crate::constants::GATED_RMS_NORM_ROWS_PER_THREAD_BLOCK;
use crate::constants::LINEAR_ROWS_KERNEL;
use crate::constants::ROUTER_LOGIT_ROWS_KERNEL;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::derive_rotary_cosines_and_sines::DeriveRotaryCosinesAndSines;
use crate::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::gated_delta_rule_heads::GatedDeltaRuleHeads;
use crate::gated_rms_norm_rows::GatedRmsNormRows;
use crate::group_expert_assignments::GroupExpertAssignments;
use crate::kv_cells::KvCells;
use crate::layer_norm_rows::LayerNormRows;
use crate::linear_rows::LinearRows;
use crate::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use crate::normalize_and_rotate_attention_heads::NormalizeAndRotateAttentionHeads;
use crate::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use crate::projection_launch_shape::ProjectionLaunchShape;
use crate::quantize_fp8_e4m3_token_rows::QuantizeFp8E4m3TokenRows;
use crate::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use crate::rms_norm_rows::RmsNormRows;
use crate::route_tokens::RouteTokens;
use crate::sigmoid_gate_elements::SigmoidGateElements;
use crate::split_output_linear_rows::SplitOutputLinearRows;
use crate::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;
use crate::swiglu_and_quantize_nvfp4_rows::SwigluAndQuantizeNvfp4Rows;
use crate::swiglu_rows::SwigluRows;
use crate::write_kv_cells::WriteKvCells;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UnsplitKernelLaunch<TCount = NonZeroU32> {
    AddRmsNormAndQuantizeRows(AddRmsNormAndQuantizeRows<TCount>),
    AddRmsNormRows(AddRmsNormRows<TCount>),
    AttendHeads(AttendHeads<TCount>),
    Calibration(CalibrationKernelLaunch<TCount>),
    CombineExpertOutputs(CombineExpertOutputs<TCount>),
    DeriveRotaryCosinesAndSines(DeriveRotaryCosinesAndSines<TCount>),
    F32AffineRows(AffineRows<TCount>),
    F32LayerNormRows(LayerNormRows<TCount>),
    F32WeightLogitRows(LinearRows<TCount>),
    PairedFp8E4m3AndBf16Projections(PairedFp8E4m3AndBf16Projections<TCount>),
    Fp8E4m3LinearRows(Fp8E4m3LinearRows<TCount>),
    Fp8E4m3SplitOutputLinearRows(Fp8E4m3SplitOutputLinearRows<TCount>),
    GatedDeltaRuleHeads(GatedDeltaRuleHeads<TCount>),
    GatedRmsNormRows(GatedRmsNormRows<TCount>),
    GroupExpertAssignments(GroupExpertAssignments<TCount>),
    LayerNormRows(LayerNormRows<TCount>),
    LinearRows(LinearRows<TCount>),
    LogitRows(LinearRows<TCount>),
    LowRankUpdatedLinearRows(LowRankUpdatedLinearRows<TCount>),
    NormalizeAndRotateAttentionHeads(NormalizeAndRotateAttentionHeads<TCount>),
    Nvfp4ExpertLinearRows(Nvfp4ExpertLinearRows<TCount>),
    Nvfp4LinearRows(Nvfp4LinearRows<TCount>),
    QuantizeFp8E4m3TokenRows(QuantizeFp8E4m3TokenRows<TCount>),
    SwigluAndQuantizeNvfp4GroupedRows(SwigluAndQuantizeNvfp4GroupedRows<TCount>),
    QuantizeNvfp4TokenRows(QuantizeNvfp4TokenRows<TCount>),
    RmsNormRows(RmsNormRows<TCount>),
    SplitOutputLinearRows(SplitOutputLinearRows<TCount>),
    RouteTokens(RouteTokens<TCount>),
    SigmoidGateElements(SigmoidGateElements<TCount>),
    SwigluAndQuantizeNvfp4Rows(SwigluAndQuantizeNvfp4Rows<TCount>),
    SwigluRows(SwigluRows<TCount>),
    WriteKvCells(WriteKvCells<TCount>),
}

impl<TCount: CountExpression> UnsplitKernelLaunch<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> UnsplitKernelLaunch {
        match self {
            Self::AddRmsNormAndQuantizeRows(arguments) => {
                UnsplitKernelLaunch::AddRmsNormAndQuantizeRows(arguments.resolve(counts))
            }
            Self::AddRmsNormRows(arguments) => {
                UnsplitKernelLaunch::AddRmsNormRows(arguments.resolve(counts))
            }
            Self::AttendHeads(arguments) => {
                UnsplitKernelLaunch::AttendHeads(arguments.resolve(counts))
            }
            Self::CombineExpertOutputs(arguments) => {
                UnsplitKernelLaunch::CombineExpertOutputs(arguments.resolve(counts))
            }
            Self::DeriveRotaryCosinesAndSines(arguments) => {
                UnsplitKernelLaunch::DeriveRotaryCosinesAndSines(arguments.resolve(counts))
            }
            Self::F32AffineRows(arguments) => {
                UnsplitKernelLaunch::F32AffineRows(arguments.resolve(counts))
            }
            Self::F32LayerNormRows(arguments) => {
                UnsplitKernelLaunch::F32LayerNormRows(arguments.resolve(counts))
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
            Self::GatedRmsNormRows(arguments) => {
                UnsplitKernelLaunch::GatedRmsNormRows(arguments.resolve(counts))
            }
            Self::GroupExpertAssignments(arguments) => {
                UnsplitKernelLaunch::GroupExpertAssignments(arguments.resolve(counts))
            }
            Self::LayerNormRows(arguments) => {
                UnsplitKernelLaunch::LayerNormRows(arguments.resolve(counts))
            }
            Self::LinearRows(arguments) => {
                UnsplitKernelLaunch::LinearRows(arguments.resolve(counts))
            }
            Self::LogitRows(arguments) => UnsplitKernelLaunch::LogitRows(arguments.resolve(counts)),
            Self::LowRankUpdatedLinearRows(arguments) => {
                UnsplitKernelLaunch::LowRankUpdatedLinearRows(arguments.resolve(counts))
            }
            Self::NormalizeAndRotateAttentionHeads(arguments) => {
                UnsplitKernelLaunch::NormalizeAndRotateAttentionHeads(arguments.resolve(counts))
            }
            Self::Nvfp4ExpertLinearRows(arguments) => {
                UnsplitKernelLaunch::Nvfp4ExpertLinearRows(arguments.resolve(counts))
            }
            Self::Nvfp4LinearRows(arguments) => {
                UnsplitKernelLaunch::Nvfp4LinearRows(arguments.resolve(counts))
            }
            Self::Calibration(launch) => UnsplitKernelLaunch::Calibration(launch.resolve(counts)),
            Self::QuantizeFp8E4m3TokenRows(arguments) => {
                UnsplitKernelLaunch::QuantizeFp8E4m3TokenRows(arguments.resolve(counts))
            }
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => {
                UnsplitKernelLaunch::SwigluAndQuantizeNvfp4GroupedRows(arguments.resolve(counts))
            }
            Self::QuantizeNvfp4TokenRows(arguments) => {
                UnsplitKernelLaunch::QuantizeNvfp4TokenRows(arguments.resolve(counts))
            }
            Self::RmsNormRows(arguments) => {
                UnsplitKernelLaunch::RmsNormRows(arguments.resolve(counts))
            }
            Self::SplitOutputLinearRows(arguments) => {
                UnsplitKernelLaunch::SplitOutputLinearRows(arguments.resolve(counts))
            }
            Self::RouteTokens(arguments) => {
                UnsplitKernelLaunch::RouteTokens(arguments.resolve(counts))
            }
            Self::SigmoidGateElements(arguments) => {
                UnsplitKernelLaunch::SigmoidGateElements(arguments.resolve(counts))
            }
            Self::SwigluAndQuantizeNvfp4Rows(arguments) => {
                UnsplitKernelLaunch::SwigluAndQuantizeNvfp4Rows(arguments.resolve(counts))
            }
            Self::SwigluRows(arguments) => {
                UnsplitKernelLaunch::SwigluRows(arguments.resolve(counts))
            }
            Self::WriteKvCells(arguments) => {
                UnsplitKernelLaunch::WriteKvCells(arguments.resolve(counts))
            }
        }
    }
}

impl UnsplitKernelLaunch {
    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::RouteTokens(_) => FixedLaunchShape::single_warp_blocks(),
            Self::GroupExpertAssignments(_)
            | Self::QuantizeNvfp4TokenRows(_)
            | Self::SigmoidGateElements(_) => FixedLaunchShape::elementwise(),
            Self::Nvfp4ExpertLinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => arguments.fixed_launch_shape(),
            Self::LogitRows(projection) => projection.fixed_launch_shape(ROUTER_LOGIT_ROWS_KERNEL),
            Self::AttendHeads(arguments) => arguments.fixed_launch_shape(),
            Self::DeriveRotaryCosinesAndSines(DeriveRotaryCosinesAndSines {
                rotated_pair_count,
                ..
            }) => FixedLaunchShape::grid(NonZeroU32::MIN, *rotated_pair_count),
            Self::SwigluAndQuantizeNvfp4Rows(_) => {
                FixedLaunchShape::elementwise_blocks_of_one_warp_per_scheduler()
            }
            Self::SwigluRows(arguments) => arguments.fixed_launch_shape(),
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
            Self::Calibration(launch) => launch.fixed_launch_shape(),
            Self::QuantizeFp8E4m3TokenRows(arguments) => arguments.fixed_launch_shape(),
            Self::PairedFp8E4m3AndBf16Projections(arguments) => arguments.fixed_launch_shape(),
            Self::AddRmsNormAndQuantizeRows(AddRmsNormAndQuantizeRows {
                norm: AddRmsNormRows { column_count, .. },
                ..
            })
            | Self::AddRmsNormRows(AddRmsNormRows { column_count, .. })
            | Self::RmsNormRows(RmsNormRows { column_count, .. }) => {
                FixedLaunchShape::block_per_row_in_whole_warps(
                    column_count.div_ceil(BF16_ELEMENTS_PER_VECTOR_ACCESS),
                )
            }
            Self::F32LayerNormRows(LayerNormRows { column_count, .. })
            | Self::LayerNormRows(LayerNormRows { column_count, .. }) => {
                FixedLaunchShape::block_per_row_in_whole_warps(*column_count)
            }
            Self::GatedRmsNormRows(_) => {
                FixedLaunchShape::warp_per_row(GATED_RMS_NORM_ROWS_PER_THREAD_BLOCK)
            }
            Self::NormalizeAndRotateAttentionHeads(arguments) => arguments.fixed_launch_shape(),
            Self::GatedDeltaRuleHeads(arguments) => arguments.fixed_launch_shape(),
            Self::CombineExpertOutputs(CombineExpertOutputs { column_count, .. }) => {
                FixedLaunchShape::block_per_row(*column_count)
            }
            Self::SplitOutputLinearRows(arguments) => arguments.fixed_launch_shape(),
            Self::WriteKvCells(WriteKvCells {
                kv_cells:
                    KvCells {
                        key_value_head_count,
                        head_dimension,
                        ..
                    },
                ..
            }) => FixedLaunchShape::grid(*key_value_head_count, *head_dimension),
        }
    }

    pub(crate) fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<CudaKernel> {
        match self {
            Self::AddRmsNormAndQuantizeRows(arguments) => {
                fixed_shape.planned_launch(arguments.kernel(), arguments.norm.token_count.get())
            }
            Self::AddRmsNormRows(AddRmsNormRows { token_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::AddRmsNormRows, token_count.get())
            }
            Self::AttendHeads(arguments) => arguments.planned_launch(fixed_shape),
            Self::DeriveRotaryCosinesAndSines(arguments) => arguments.planned_launch(fixed_shape),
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
            Self::F32LayerNormRows(LayerNormRows { row_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::F32LayerNormRows, row_count.get())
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
            Self::GatedRmsNormRows(GatedRmsNormRows {
                token_count,
                heads_per_token,
                ..
            }) => fixed_shape.planned_launch(
                CudaKernel::GatedRmsNormRows,
                token_count
                    .get()
                    .saturating_mul(heads_per_token.get())
                    .div_ceil(GATED_RMS_NORM_ROWS_PER_THREAD_BLOCK.get()),
            ),
            Self::NormalizeAndRotateAttentionHeads(arguments) => {
                arguments.planned_launch(fixed_shape)
            }
            Self::LayerNormRows(LayerNormRows { row_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::LayerNormRows, row_count.get())
            }
            Self::LinearRows(projection) => {
                projection.planned_launch(LINEAR_ROWS_KERNEL, fixed_shape)
            }
            Self::LowRankUpdatedLinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::Nvfp4LinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::Calibration(launch) => launch.planned_launch(fixed_shape),
            Self::QuantizeFp8E4m3TokenRows(QuantizeFp8E4m3TokenRows { token_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::QuantizeFp8E4m3TokenRows, token_count.get())
            }
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => {
                arguments.planned_launch(fixed_shape)
            }
            Self::QuantizeNvfp4TokenRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::RmsNormRows(RmsNormRows { token_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::RmsNormRows, token_count.get())
            }
            Self::SplitOutputLinearRows(arguments) => arguments.planned_launch(fixed_shape),
            Self::SigmoidGateElements(SigmoidGateElements { element_count, .. }) => fixed_shape
                .planned_elementwise_launch(CudaKernel::SigmoidGateElements, *element_count),
            Self::SwigluAndQuantizeNvfp4Rows(arguments) => arguments.planned_launch(fixed_shape),
            Self::SwigluRows(SwigluRows { token_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::SwigluRows, token_count.get())
            }
            Self::WriteKvCells(WriteKvCells {
                token_count,
                kv_cells: KvCells { element, .. },
                ..
            }) => fixed_shape.planned_launch(element.write_kernel(), token_count.get()),
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of arguments the kernel cannot be launched with.
    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        match self {
            Self::AddRmsNormAndQuantizeRows(arguments) => arguments.validate(),
            Self::AddRmsNormRows(arguments) => {
                arguments.validate_for_kernel(CudaKernel::AddRmsNormRows)
            }
            Self::AttendHeads(arguments) => arguments.validate(),
            Self::CombineExpertOutputs(arguments) => arguments.validate(),
            Self::DeriveRotaryCosinesAndSines(arguments) => arguments.validate(),
            Self::GroupExpertAssignments(arguments) => arguments.validate(),
            Self::LogitRows(arguments) => {
                arguments.validate_projection(ROUTER_LOGIT_ROWS_KERNEL, fixed_shape)
            }
            Self::Nvfp4ExpertLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::RouteTokens(arguments) => arguments.validate(),
            Self::F32AffineRows(arguments) => arguments.validate(fixed_shape),
            Self::F32LayerNormRows(arguments) => arguments.validate_f32_layer_norm_rows(),
            Self::F32WeightLogitRows(arguments) => {
                arguments.validate_f32_weight_logit_rows(fixed_shape)
            }
            Self::Fp8E4m3LinearRows(arguments) => arguments.validate(fixed_shape),
            Self::Fp8E4m3SplitOutputLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::PairedFp8E4m3AndBf16Projections(arguments) => arguments.validate(fixed_shape),
            Self::GatedDeltaRuleHeads(arguments) => arguments.validate(),
            Self::GatedRmsNormRows(arguments) => arguments.validate(),
            Self::LayerNormRows(arguments) => arguments.validate_layer_norm_rows(),
            Self::LinearRows(arguments) => arguments.validate_linear_rows(fixed_shape),
            Self::LowRankUpdatedLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::NormalizeAndRotateAttentionHeads(arguments) => arguments.validate(),
            Self::Nvfp4LinearRows(arguments) => arguments.validate(fixed_shape),
            Self::Calibration(launch) => launch.validate(),
            Self::QuantizeFp8E4m3TokenRows(arguments) => arguments.validate(),
            Self::SwigluAndQuantizeNvfp4GroupedRows(arguments) => arguments.validate(),
            Self::QuantizeNvfp4TokenRows(arguments) => arguments.validate(),
            Self::RmsNormRows(arguments) => arguments.validate(),
            Self::SplitOutputLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::SigmoidGateElements(arguments) => arguments.validate(),
            Self::SwigluAndQuantizeNvfp4Rows(arguments) => arguments.validate(),
            Self::SwigluRows(arguments) => arguments.validate(fixed_shape),
            Self::WriteKvCells(arguments) => arguments.validate(),
        }
    }
}

impl<TCount> WithoutBuffers for UnsplitKernelLaunch<TCount> {
    fn without_buffers(self) -> Self {
        match self {
            Self::AddRmsNormAndQuantizeRows(add_rms_norm_and_quantize_rows) => {
                Self::AddRmsNormAndQuantizeRows(add_rms_norm_and_quantize_rows.without_buffers())
            }
            Self::AddRmsNormRows(add_rms_norm_rows) => {
                Self::AddRmsNormRows(add_rms_norm_rows.without_buffers())
            }
            Self::AttendHeads(attend_heads) => Self::AttendHeads(attend_heads.without_buffers()),
            Self::Calibration(calibration) => Self::Calibration(calibration.without_buffers()),
            Self::CombineExpertOutputs(combine_expert_outputs) => {
                Self::CombineExpertOutputs(combine_expert_outputs.without_buffers())
            }
            Self::DeriveRotaryCosinesAndSines(derive_rotary_cosines_and_sines) => {
                Self::DeriveRotaryCosinesAndSines(derive_rotary_cosines_and_sines.without_buffers())
            }
            Self::F32AffineRows(f32_affine_rows) => {
                Self::F32AffineRows(f32_affine_rows.without_buffers())
            }
            Self::F32LayerNormRows(f32_layer_norm_rows) => {
                Self::F32LayerNormRows(f32_layer_norm_rows.without_buffers())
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
            Self::GatedRmsNormRows(gated_rms_norm_rows) => {
                Self::GatedRmsNormRows(gated_rms_norm_rows.without_buffers())
            }
            Self::GroupExpertAssignments(group_expert_assignments) => {
                Self::GroupExpertAssignments(group_expert_assignments.without_buffers())
            }
            Self::LayerNormRows(layer_norm_rows) => {
                Self::LayerNormRows(layer_norm_rows.without_buffers())
            }
            Self::LinearRows(linear_rows) => Self::LinearRows(linear_rows.without_buffers()),
            Self::LogitRows(logit_rows) => Self::LogitRows(logit_rows.without_buffers()),
            Self::LowRankUpdatedLinearRows(low_rank_updated_linear_rows) => {
                Self::LowRankUpdatedLinearRows(low_rank_updated_linear_rows.without_buffers())
            }
            Self::NormalizeAndRotateAttentionHeads(normalize_and_rotate_attention_heads) => {
                Self::NormalizeAndRotateAttentionHeads(
                    normalize_and_rotate_attention_heads.without_buffers(),
                )
            }
            Self::Nvfp4ExpertLinearRows(nvfp4_expert_linear_rows) => {
                Self::Nvfp4ExpertLinearRows(nvfp4_expert_linear_rows.without_buffers())
            }
            Self::Nvfp4LinearRows(nvfp4_linear_rows) => {
                Self::Nvfp4LinearRows(nvfp4_linear_rows.without_buffers())
            }
            Self::QuantizeFp8E4m3TokenRows(quantize_fp8_e4m3_token_rows) => {
                Self::QuantizeFp8E4m3TokenRows(quantize_fp8_e4m3_token_rows.without_buffers())
            }
            Self::SwigluAndQuantizeNvfp4GroupedRows(swiglu_and_quantize_nvfp4_grouped_rows) => {
                Self::SwigluAndQuantizeNvfp4GroupedRows(
                    swiglu_and_quantize_nvfp4_grouped_rows.without_buffers(),
                )
            }
            Self::QuantizeNvfp4TokenRows(quantize_nvfp4_token_rows) => {
                Self::QuantizeNvfp4TokenRows(quantize_nvfp4_token_rows.without_buffers())
            }
            Self::RmsNormRows(rms_norm_rows) => Self::RmsNormRows(rms_norm_rows.without_buffers()),
            Self::SplitOutputLinearRows(split_output_linear_rows) => {
                Self::SplitOutputLinearRows(split_output_linear_rows.without_buffers())
            }
            Self::RouteTokens(route_tokens) => Self::RouteTokens(route_tokens.without_buffers()),
            Self::SigmoidGateElements(sigmoid_gate_elements) => {
                Self::SigmoidGateElements(sigmoid_gate_elements.without_buffers())
            }
            Self::SwigluAndQuantizeNvfp4Rows(swiglu_and_quantize_nvfp4_rows) => {
                Self::SwigluAndQuantizeNvfp4Rows(swiglu_and_quantize_nvfp4_rows.without_buffers())
            }
            Self::SwigluRows(swiglu_rows) => Self::SwigluRows(swiglu_rows.without_buffers()),
            Self::WriteKvCells(write_kv_cells) => {
                Self::WriteKvCells(write_kv_cells.without_buffers())
            }
        }
    }
}
