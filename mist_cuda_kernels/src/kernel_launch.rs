use std::num::NonZeroU32;

use crate::add_elements::AddElements;
use crate::affine_rows::AffineRows;
use crate::attend_heads::AttendHeads;
use crate::causal_convolve_channels::CausalConvolveChannels;
use crate::count_expression::CountExpression;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::gated_delta_rule_heads::GatedDeltaRuleHeads;
use crate::gated_rms_norm_rows::GatedRmsNormRows;
use crate::gather_embedding_rows::GatherEmbeddingRows;
use crate::l2_normalize_rows::L2NormalizeRows;
use crate::layer_norm_rows::LayerNormRows;
use crate::linear_rows::LinearRows;
use crate::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use crate::rms_norm_rows::RmsNormRows;
use crate::rotate_heads::RotateHeads;
use crate::sigmoid_gate_elements::SigmoidGateElements;
use crate::swiglu_elements::SwigluElements;
use crate::write_key_value_slots::WriteKeyValueSlots;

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
    WriteKeyValueSlots(WriteKeyValueSlots<TCount>),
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
            Self::WriteKeyValueSlots(arguments) => {
                KernelLaunch::WriteKeyValueSlots(arguments.resolve(counts))
            }
        }
    }
}

impl KernelLaunch {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn launch(self, kernels: &CudaKernels) -> Result<(), CudaKernelsError> {
        match self {
            Self::AddElements(arguments) => kernels.launch_add_elements(arguments),
            Self::AttendHeads(arguments) => kernels.launch_attend_heads(arguments),
            Self::CausalConvolveChannels(arguments) => {
                kernels.launch_causal_convolve_channels(arguments)
            }
            Self::F32AffineRows(arguments) => kernels.launch_f32_affine_rows(arguments),
            Self::F32LayerNormRows(arguments) => kernels.launch_f32_layer_norm_rows(arguments),
            Self::F32WeightLogitRows(arguments) => kernels.launch_f32_weight_logit_rows(arguments),
            Self::GatedDeltaRuleHeads(arguments) => {
                kernels.launch_gated_delta_rule_heads(arguments)
            }
            Self::GatedRmsNormRows(arguments) => kernels.launch_gated_rms_norm_rows(arguments),
            Self::GatherEmbeddingRows(arguments) => kernels.launch_gather_embedding_rows(arguments),
            Self::GatherF32EmbeddingRows(arguments) => {
                kernels.launch_gather_f32_embedding_rows(arguments)
            }
            Self::L2NormalizeRows(arguments) => kernels.launch_l2_normalize_rows(arguments),
            Self::LayerNormRows(arguments) => kernels.launch_layer_norm_rows(arguments),
            Self::LinearRows(arguments) => kernels.launch_linear_rows(arguments),
            Self::LowRankUpdatedLinearRows(arguments) => {
                kernels.launch_low_rank_updated_linear_rows(arguments)
            }
            Self::RmsNormRows(arguments) => kernels.launch_rms_norm_rows(arguments),
            Self::RotateHeads(arguments) => kernels.launch_rotate_heads(arguments),
            Self::SigmoidGateElements(arguments) => kernels.launch_sigmoid_gate_elements(arguments),
            Self::SwigluElements(arguments) => kernels.launch_swiglu_elements(arguments),
            Self::WriteKeyValueSlots(arguments) => kernels.launch_write_key_value_slots(arguments),
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of arguments the kernel cannot be launched with.
    pub fn validate(&self) -> Result<(), CudaKernelsError> {
        match self {
            Self::AddElements(arguments) => arguments.validate(),
            Self::AttendHeads(arguments) => arguments.validate(),
            Self::CausalConvolveChannels(arguments) => arguments.validate(),
            Self::F32AffineRows(arguments) => arguments.validate(),
            Self::F32LayerNormRows(arguments) => arguments.validate_f32_layer_norm_rows(),
            Self::F32WeightLogitRows(arguments) => arguments.validate_f32_weight_logit_rows(),
            Self::GatedDeltaRuleHeads(arguments) => arguments.validate(),
            Self::GatedRmsNormRows(arguments) => arguments.validate(),
            Self::GatherEmbeddingRows(arguments) => arguments.validate_gather_embedding_rows(),
            Self::GatherF32EmbeddingRows(arguments) => {
                arguments.validate_gather_f32_embedding_rows()
            }
            Self::L2NormalizeRows(arguments) => arguments.validate(),
            Self::LayerNormRows(arguments) => arguments.validate_layer_norm_rows(),
            Self::LinearRows(arguments) => arguments.validate_linear_rows(),
            Self::LowRankUpdatedLinearRows(arguments) => arguments.validate(),
            Self::RmsNormRows(arguments) => arguments.validate(),
            Self::RotateHeads(arguments) => arguments.validate(),
            Self::SigmoidGateElements(arguments) => arguments.validate(),
            Self::SwigluElements(arguments) => arguments.validate(),
            Self::WriteKeyValueSlots(arguments) => arguments.validate(),
        }
    }
}
