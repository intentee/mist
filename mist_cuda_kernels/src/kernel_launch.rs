use std::ffi::c_uint;
use std::num::NonZeroU32;

use crate::add_elements::AddElements;
use crate::affine_rows::AffineRows;
use crate::attend_heads::AttendHeads;
use crate::causal_convolve_channels::CausalConvolveChannels;
use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::convolution_states::ConvolutionStates;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_states::DeltaRuleStates;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::gated_delta_rule_heads::GatedDeltaRuleHeads;
use crate::gated_rms_norm_rows::GatedRmsNormRows;
use crate::gather_embedding_rows::GatherEmbeddingRows;
use crate::kv_cells::KvCells;
use crate::l2_normalize_rows::L2NormalizeRows;
use crate::layer_norm_rows::LayerNormRows;
use crate::linear_rows::LinearRows;
use crate::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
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
    GatedDeltaRuleHeads(GatedDeltaRuleHeads<TCount>),
    GatedRmsNormRows(GatedRmsNormRows<TCount>),
    GatherEmbeddingRows(GatherEmbeddingRows<TCount>),
    GatherF32EmbeddingRows(GatherEmbeddingRows<TCount>),
    L2NormalizeRows(L2NormalizeRows<TCount>),
    LayerNormRows(LayerNormRows<TCount>),
    LinearRows(LinearRows<TCount>),
    LowRankUpdatedLinearRows(LowRankUpdatedLinearRows<TCount>),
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
    pub(crate) const fn block_count_x(&self) -> c_uint {
        match self {
            Self::AddElements(AddElements { element_count, .. })
            | Self::SigmoidGateElements(SigmoidGateElements { element_count, .. })
            | Self::SwigluElements(SwigluElements { element_count, .. }) => {
                element_count.get().div_ceil(MAX_THREADS_PER_BLOCK)
            }
            Self::AttendHeads(AttendHeads { token_count, .. })
            | Self::GatherEmbeddingRows(GatherEmbeddingRows { token_count, .. })
            | Self::GatherF32EmbeddingRows(GatherEmbeddingRows { token_count, .. })
            | Self::RotateHeads(RotateHeads { token_count, .. })
            | Self::WriteKvCells(WriteKvCells { token_count, .. }) => token_count.get(),
            Self::CausalConvolveChannels(CausalConvolveChannels {
                sequences: StateSlotSequences { sequence_count, .. },
                ..
            })
            | Self::GatedDeltaRuleHeads(GatedDeltaRuleHeads {
                sequences: StateSlotSequences { sequence_count, .. },
                ..
            }) => sequence_count.get(),
            Self::F32AffineRows(AffineRows {
                projection: LinearRows { row_count, .. },
                ..
            })
            | Self::F32LayerNormRows(LayerNormRows { row_count, .. })
            | Self::F32WeightLogitRows(LinearRows { row_count, .. })
            | Self::GatedRmsNormRows(GatedRmsNormRows { row_count, .. })
            | Self::L2NormalizeRows(L2NormalizeRows { row_count, .. })
            | Self::LayerNormRows(LayerNormRows { row_count, .. })
            | Self::LinearRows(LinearRows { row_count, .. })
            | Self::LowRankUpdatedLinearRows(LowRankUpdatedLinearRows {
                linear_rows: LinearRows { row_count, .. },
                ..
            })
            | Self::RmsNormRows(RmsNormRows { row_count, .. }) => row_count.get(),
        }
    }

    pub(crate) const fn cuda_kernel(&self) -> CudaKernel {
        match self {
            Self::AddElements(_) => CudaKernel::AddElements,
            Self::AttendHeads(_) => CudaKernel::AttendHeads,
            Self::CausalConvolveChannels(_) => CudaKernel::CausalConvolveChannels,
            Self::F32AffineRows(_) => CudaKernel::F32AffineRows,
            Self::F32LayerNormRows(_) => CudaKernel::F32LayerNormRows,
            Self::F32WeightLogitRows(_) => CudaKernel::F32WeightLogitRows,
            Self::GatedDeltaRuleHeads(_) => CudaKernel::GatedDeltaRuleHeads,
            Self::GatedRmsNormRows(_) => CudaKernel::GatedRmsNormRows,
            Self::GatherEmbeddingRows(_) => CudaKernel::GatherEmbeddingRows,
            Self::GatherF32EmbeddingRows(_) => CudaKernel::GatherF32EmbeddingRows,
            Self::L2NormalizeRows(_) => CudaKernel::L2NormalizeRows,
            Self::LayerNormRows(_) => CudaKernel::LayerNormRows,
            Self::LinearRows(_) => CudaKernel::LinearRows,
            Self::LowRankUpdatedLinearRows(_) => CudaKernel::LowRankUpdatedLinearRows,
            Self::RmsNormRows(_) => CudaKernel::RmsNormRows,
            Self::RotateHeads(_) => CudaKernel::RotateHeads,
            Self::SigmoidGateElements(_) => CudaKernel::SigmoidGateElements,
            Self::SwigluElements(_) => CudaKernel::SwigluElements,
            Self::WriteKvCells(_) => CudaKernel::WriteKvCells,
        }
    }

    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        match self {
            Self::AddElements(_) | Self::SigmoidGateElements(_) | Self::SwigluElements(_) => {
                FixedLaunchShape::elementwise()
            }
            Self::AttendHeads(AttendHeads {
                query_head_count,
                kv_cells: KvCells { head_dimension, .. },
                ..
            }) => FixedLaunchShape::grid(*query_head_count, *head_dimension),
            Self::CausalConvolveChannels(CausalConvolveChannels {
                states: ConvolutionStates { channel_count, .. },
                ..
            }) => FixedLaunchShape::channel_blocks(*channel_count),
            Self::F32AffineRows(AffineRows {
                projection:
                    LinearRows {
                        output_column_count,
                        ..
                    },
                ..
            })
            | Self::F32WeightLogitRows(LinearRows {
                output_column_count,
                ..
            })
            | Self::LinearRows(LinearRows {
                output_column_count,
                ..
            })
            | Self::LowRankUpdatedLinearRows(LowRankUpdatedLinearRows {
                linear_rows:
                    LinearRows {
                        output_column_count,
                        ..
                    },
                ..
            }) => FixedLaunchShape::projection(*output_column_count),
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
                        value_dimension,
                        ..
                    },
                ..
            }) => FixedLaunchShape::grid(*value_head_count, *value_dimension),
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
            Self::RmsNormRows(arguments) => arguments.validate(),
            Self::RotateHeads(arguments) => arguments.validate(),
            Self::SigmoidGateElements(arguments) => arguments.validate(),
            Self::SwigluElements(arguments) => arguments.validate(),
            Self::WriteKvCells(arguments) => arguments.validate(),
        }
    }
}
