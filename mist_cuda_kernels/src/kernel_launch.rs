use std::num::NonZeroU32;

use crate::add_elements::AddElements;
use crate::affine_rows::AffineRows;
use crate::attend_heads::AttendHeads;
use crate::causal_convolve_channels::CausalConvolveChannels;
use crate::constants::F32_AFFINE_ROWS_KERNEL;
use crate::constants::F32_WEIGHT_LOGIT_ROWS_KERNEL;
use crate::constants::LINEAR_ROWS_KERNEL;
use crate::convolution_states::ConvolutionStates;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_states::DeltaRuleStates;
use crate::derive_delta_rule_token_gates::DeriveDeltaRuleTokenGates;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::gated_delta_rule_heads::GatedDeltaRuleHeads;
use crate::gated_rms_norm_rows::GatedRmsNormRows;
use crate::gather_embedding_rows::GatherEmbeddingRows;
use crate::kv_cells::KvCells;
use crate::l2_normalize_rows::L2NormalizeRows;
use crate::layer_norm_rows::LayerNormRows;
use crate::linear_rows::LinearRows;
use crate::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::planned_kernel_launch::PlannedKernelLaunch;
use crate::rms_norm_rows::RmsNormRows;
use crate::rotate_heads::RotateHeads;
use crate::sigmoid_gate_elements::SigmoidGateElements;
use crate::state_slot_sequences::StateSlotSequences;
use crate::swiglu_elements::SwigluElements;
use crate::write_kv_cells::WriteKvCells;

#[derive(Clone, Copy, Debug)]
pub enum KernelLaunch<TCount = NonZeroU32> {
    AddElements(AddElements<TCount>),
    AttendHeads(AttendHeads<TCount>),
    CausalConvolveChannels(CausalConvolveChannels<TCount>),
    F32AffineRows(AffineRows<TCount>),
    F32LayerNormRows(LayerNormRows<TCount>),
    F32WeightLogitRows(LinearRows<TCount>),
    DeriveDeltaRuleTokenGates(DeriveDeltaRuleTokenGates<TCount>),
    GatedDeltaRuleHeads(GatedDeltaRuleHeads<TCount>),
    GatedRmsNormRows(GatedRmsNormRows<TCount>),
    GatherEmbeddingRows(GatherEmbeddingRows<TCount>),
    GatherF32EmbeddingRows(GatherEmbeddingRows<TCount>),
    L2NormalizeRows(L2NormalizeRows<TCount>),
    LayerNormRows(LayerNormRows<TCount>),
    LinearRows(LinearRows<TCount>),
    LowRankUpdatedLinearRows(LowRankUpdatedLinearRows<TCount>),
    Nvfp4LinearRows(Nvfp4LinearRows<TCount>),
    RmsNormRows(RmsNormRows<TCount>),
    RotateHeads(RotateHeads<TCount>),
    SigmoidGateElements(SigmoidGateElements<TCount>),
    SwigluElements(SwigluElements<TCount>),
    WriteKvCells(WriteKvCells<TCount>),
}

impl<TCount: CountExpression> KernelLaunch<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> KernelLaunch {
        match self {
            Self::AddElements(arguments) => KernelLaunch::AddElements(arguments.resolve(counts)),
            Self::AttendHeads(arguments) => KernelLaunch::AttendHeads(arguments.resolve(counts)),
            Self::CausalConvolveChannels(arguments) => {
                KernelLaunch::CausalConvolveChannels(arguments.resolve(counts))
            }
            Self::F32AffineRows(arguments) => {
                KernelLaunch::F32AffineRows(arguments.resolve(counts))
            }
            Self::F32LayerNormRows(arguments) => {
                KernelLaunch::F32LayerNormRows(arguments.resolve(counts))
            }
            Self::F32WeightLogitRows(arguments) => {
                KernelLaunch::F32WeightLogitRows(arguments.resolve(counts))
            }
            Self::DeriveDeltaRuleTokenGates(arguments) => {
                KernelLaunch::DeriveDeltaRuleTokenGates(arguments.resolve(counts))
            }
            Self::GatedDeltaRuleHeads(arguments) => {
                KernelLaunch::GatedDeltaRuleHeads(arguments.resolve(counts))
            }
            Self::GatedRmsNormRows(arguments) => {
                KernelLaunch::GatedRmsNormRows(arguments.resolve(counts))
            }
            Self::GatherEmbeddingRows(arguments) => {
                KernelLaunch::GatherEmbeddingRows(arguments.resolve(counts))
            }
            Self::GatherF32EmbeddingRows(arguments) => {
                KernelLaunch::GatherF32EmbeddingRows(arguments.resolve(counts))
            }
            Self::L2NormalizeRows(arguments) => {
                KernelLaunch::L2NormalizeRows(arguments.resolve(counts))
            }
            Self::LayerNormRows(arguments) => {
                KernelLaunch::LayerNormRows(arguments.resolve(counts))
            }
            Self::LinearRows(arguments) => KernelLaunch::LinearRows(arguments.resolve(counts)),
            Self::LowRankUpdatedLinearRows(arguments) => {
                KernelLaunch::LowRankUpdatedLinearRows(arguments.resolve(counts))
            }
            Self::Nvfp4LinearRows(arguments) => {
                KernelLaunch::Nvfp4LinearRows(arguments.resolve(counts))
            }
            Self::RmsNormRows(arguments) => KernelLaunch::RmsNormRows(arguments.resolve(counts)),
            Self::RotateHeads(arguments) => KernelLaunch::RotateHeads(arguments.resolve(counts)),
            Self::SigmoidGateElements(arguments) => {
                KernelLaunch::SigmoidGateElements(arguments.resolve(counts))
            }
            Self::SwigluElements(arguments) => {
                KernelLaunch::SwigluElements(arguments.resolve(counts))
            }
            Self::WriteKvCells(arguments) => KernelLaunch::WriteKvCells(arguments.resolve(counts)),
        }
    }
}

impl KernelLaunch {
    pub(crate) fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::AddElements(_) | Self::SigmoidGateElements(_) | Self::SwigluElements(_) => {
                FixedLaunchShape::elementwise()
            }
            Self::DeriveDeltaRuleTokenGates(_) => FixedLaunchShape::single_warp_blocks(),
            Self::AttendHeads(AttendHeads {
                query_head_count,
                kv_cells: KvCells { head_dimension, .. },
                ..
            }) => FixedLaunchShape::grid(*query_head_count, *head_dimension),
            Self::CausalConvolveChannels(CausalConvolveChannels {
                states: ConvolutionStates { channel_count, .. },
                ..
            }) => FixedLaunchShape::channel_blocks(*channel_count),
            Self::F32AffineRows(AffineRows { projection, .. }) => FixedLaunchShape::projection(
                projection.output_column_count,
                projection.row_tiling(F32_AFFINE_ROWS_KERNEL),
            ),
            Self::F32WeightLogitRows(projection) => FixedLaunchShape::projection(
                projection.output_column_count,
                projection.row_tiling(F32_WEIGHT_LOGIT_ROWS_KERNEL),
            ),
            Self::LinearRows(projection) => FixedLaunchShape::projection(
                projection.output_column_count,
                projection.row_tiling(LINEAR_ROWS_KERNEL),
            ),
            Self::LowRankUpdatedLinearRows(arguments) => FixedLaunchShape::projection(
                arguments.linear_rows.output_column_count,
                arguments.row_tiling(),
            ),
            Self::Nvfp4LinearRows(arguments) => {
                FixedLaunchShape::projection(arguments.output_column_count, arguments.row_tiling())
            }
            Self::F32LayerNormRows(LayerNormRows { column_count, .. })
            | Self::GatedRmsNormRows(GatedRmsNormRows { column_count, .. })
            | Self::L2NormalizeRows(L2NormalizeRows { column_count, .. })
            | Self::LayerNormRows(LayerNormRows { column_count, .. })
            | Self::RmsNormRows(RmsNormRows { column_count, .. }) => {
                FixedLaunchShape::whole_warp_row(*column_count)
            }
            Self::GatedDeltaRuleHeads(GatedDeltaRuleHeads {
                states:
                    DeltaRuleStates {
                        value_head_count,
                        key_dimension,
                        value_dimension,
                        ..
                    },
                ..
            }) => FixedLaunchShape::delta_rule_column_parts(
                *value_head_count,
                *key_dimension,
                *value_dimension,
            ),
            Self::GatherEmbeddingRows(GatherEmbeddingRows { column_count, .. })
            | Self::GatherF32EmbeddingRows(GatherEmbeddingRows { column_count, .. }) => {
                FixedLaunchShape::capped_row(*column_count)
            }
            Self::RotateHeads(RotateHeads {
                head_count,
                rotated_pair_count,
                ..
            }) => FixedLaunchShape::grid(*head_count, *rotated_pair_count),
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

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch {
        match self {
            Self::AddElements(AddElements { element_count, .. }) => fixed_shape.planned_launch(
                CudaKernel::AddElements,
                element_count.get().div_ceil(fixed_shape.threads_per_block),
            ),
            Self::AttendHeads(AttendHeads { token_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::AttendHeads, token_count.get())
            }
            Self::CausalConvolveChannels(CausalConvolveChannels {
                sequences: StateSlotSequences { sequence_count, .. },
                ..
            }) => {
                fixed_shape.planned_launch(CudaKernel::CausalConvolveChannels, sequence_count.get())
            }
            Self::F32AffineRows(AffineRows {
                projection: LinearRows { row_count, .. },
                ..
            }) => fixed_shape.planned_projection_launch(
                *row_count,
                F32_AFFINE_ROWS_KERNEL.rows_kernel,
                F32_AFFINE_ROWS_KERNEL.row_tiles_kernel,
            ),
            Self::F32LayerNormRows(LayerNormRows { row_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::F32LayerNormRows, row_count.get())
            }
            Self::F32WeightLogitRows(LinearRows { row_count, .. }) => fixed_shape
                .planned_projection_launch(
                    *row_count,
                    F32_WEIGHT_LOGIT_ROWS_KERNEL.rows_kernel,
                    F32_WEIGHT_LOGIT_ROWS_KERNEL.row_tiles_kernel,
                ),
            Self::DeriveDeltaRuleTokenGates(arguments) => fixed_shape.planned_launch(
                CudaKernel::DeriveDeltaRuleTokenGates,
                arguments
                    .saturating_token_gate_count()
                    .div_ceil(fixed_shape.threads_per_block),
            ),
            Self::GatedDeltaRuleHeads(GatedDeltaRuleHeads {
                sequences: StateSlotSequences { sequence_count, .. },
                ..
            }) => fixed_shape.planned_launch(CudaKernel::GatedDeltaRuleHeads, sequence_count.get()),
            Self::GatedRmsNormRows(GatedRmsNormRows { row_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::GatedRmsNormRows, row_count.get())
            }
            Self::GatherEmbeddingRows(GatherEmbeddingRows { token_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::GatherEmbeddingRows, token_count.get())
            }
            Self::GatherF32EmbeddingRows(GatherEmbeddingRows { token_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::GatherF32EmbeddingRows, token_count.get())
            }
            Self::L2NormalizeRows(L2NormalizeRows { row_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::L2NormalizeRows, row_count.get())
            }
            Self::LayerNormRows(LayerNormRows { row_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::LayerNormRows, row_count.get())
            }
            Self::LinearRows(LinearRows { row_count, .. }) => fixed_shape
                .planned_projection_launch(
                    *row_count,
                    LINEAR_ROWS_KERNEL.rows_kernel,
                    LINEAR_ROWS_KERNEL.row_tiles_kernel,
                ),
            Self::LowRankUpdatedLinearRows(LowRankUpdatedLinearRows {
                linear_rows: LinearRows { row_count, .. },
                ..
            }) => fixed_shape.planned_projection_launch(
                *row_count,
                CudaKernel::LowRankUpdatedLinearRows,
                CudaKernel::LowRankUpdatedLinearRowTiles,
            ),
            Self::Nvfp4LinearRows(Nvfp4LinearRows { row_count, .. }) => fixed_shape
                .planned_projection_launch(
                    *row_count,
                    CudaKernel::Nvfp4LinearRows,
                    CudaKernel::Nvfp4LinearRowTiles,
                ),
            Self::RmsNormRows(RmsNormRows { row_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::RmsNormRows, row_count.get())
            }
            Self::RotateHeads(RotateHeads { token_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::RotateHeads, token_count.get())
            }
            Self::SigmoidGateElements(SigmoidGateElements { element_count, .. }) => fixed_shape
                .planned_launch(
                    CudaKernel::SigmoidGateElements,
                    element_count.get().div_ceil(fixed_shape.threads_per_block),
                ),
            Self::SwigluElements(SwigluElements { element_count, .. }) => fixed_shape
                .planned_launch(
                    CudaKernel::SwigluElements,
                    element_count.get().div_ceil(fixed_shape.threads_per_block),
                ),
            Self::WriteKvCells(WriteKvCells { token_count, .. }) => {
                fixed_shape.planned_launch(CudaKernel::WriteKvCells, token_count.get())
            }
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of arguments the kernel cannot be launched with.
    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        match self {
            Self::AddElements(arguments) => arguments.validate(),
            Self::AttendHeads(arguments) => arguments.validate(),
            Self::CausalConvolveChannels(arguments) => arguments.validate(fixed_shape),
            Self::F32AffineRows(arguments) => arguments.validate(fixed_shape),
            Self::F32LayerNormRows(arguments) => arguments.validate_f32_layer_norm_rows(),
            Self::F32WeightLogitRows(arguments) => {
                arguments.validate_f32_weight_logit_rows(fixed_shape)
            }
            Self::DeriveDeltaRuleTokenGates(arguments) => arguments.validate(),
            Self::GatedDeltaRuleHeads(arguments) => arguments.validate(),
            Self::GatedRmsNormRows(arguments) => arguments.validate(),
            Self::GatherEmbeddingRows(arguments) => arguments.validate_gather_embedding_rows(),
            Self::GatherF32EmbeddingRows(arguments) => {
                arguments.validate_gather_f32_embedding_rows()
            }
            Self::L2NormalizeRows(arguments) => arguments.validate(),
            Self::LayerNormRows(arguments) => arguments.validate_layer_norm_rows(),
            Self::LinearRows(arguments) => arguments.validate_linear_rows(fixed_shape),
            Self::LowRankUpdatedLinearRows(arguments) => arguments.validate(fixed_shape),
            Self::Nvfp4LinearRows(arguments) => arguments.validate(fixed_shape),
            Self::RmsNormRows(arguments) => arguments.validate(),
            Self::RotateHeads(arguments) => arguments.validate(),
            Self::SigmoidGateElements(arguments) => arguments.validate(),
            Self::SwigluElements(arguments) => arguments.validate(),
            Self::WriteKvCells(arguments) => arguments.validate(),
        }
    }
}
