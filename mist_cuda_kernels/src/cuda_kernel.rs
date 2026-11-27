use std::ffi::CStr;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaKernel {
    AddElements,
    AttendHeads,
    CausalConvolveChannels,
    F32AffineRows,
    F32LayerNormRows,
    F32WeightLogitRows,
    GatedDeltaRuleHeads,
    GatedRmsNormRows,
    GatherEmbeddingRows,
    GatherF32EmbeddingRows,
    L2NormalizeRows,
    LayerNormRows,
    LinearRows,
    LogitRows,
    LowRankUpdatedLinearRows,
    RmsNormRows,
    RotateHeads,
    SigmoidGateElements,
    SwigluElements,
    WriteKeyValueSlots,
}

impl CudaKernel {
    #[must_use]
    pub const fn all() -> [Self; 20] {
        [
            Self::AddElements,
            Self::AttendHeads,
            Self::CausalConvolveChannels,
            Self::F32AffineRows,
            Self::F32LayerNormRows,
            Self::F32WeightLogitRows,
            Self::GatedDeltaRuleHeads,
            Self::GatedRmsNormRows,
            Self::GatherEmbeddingRows,
            Self::GatherF32EmbeddingRows,
            Self::L2NormalizeRows,
            Self::LayerNormRows,
            Self::LinearRows,
            Self::LogitRows,
            Self::LowRankUpdatedLinearRows,
            Self::RmsNormRows,
            Self::RotateHeads,
            Self::SigmoidGateElements,
            Self::SwigluElements,
            Self::WriteKeyValueSlots,
        ]
    }

    #[must_use]
    pub const fn cubin(self) -> &'static [u8] {
        match self {
            Self::AddElements => include_bytes!(concat!(env!("OUT_DIR"), "/add_elements.cubin")),
            Self::AttendHeads => include_bytes!(concat!(env!("OUT_DIR"), "/attend_heads.cubin")),
            Self::CausalConvolveChannels => {
                include_bytes!(concat!(env!("OUT_DIR"), "/causal_convolve_channels.cubin"))
            }
            Self::F32AffineRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/f32_affine_rows.cubin"))
            }
            Self::F32LayerNormRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/f32_layer_norm_rows.cubin"))
            }
            Self::F32WeightLogitRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/f32_weight_logit_rows.cubin"))
            }
            Self::GatedDeltaRuleHeads => {
                include_bytes!(concat!(env!("OUT_DIR"), "/gated_delta_rule_heads.cubin"))
            }
            Self::GatedRmsNormRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/gated_rms_norm_rows.cubin"))
            }
            Self::GatherEmbeddingRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/gather_embedding_rows.cubin"))
            }
            Self::GatherF32EmbeddingRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/gather_f32_embedding_rows.cubin"))
            }
            Self::L2NormalizeRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/l2_normalize_rows.cubin"))
            }
            Self::LayerNormRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/layer_norm_rows.cubin"))
            }
            Self::LinearRows => include_bytes!(concat!(env!("OUT_DIR"), "/linear_rows.cubin")),
            Self::LogitRows => include_bytes!(concat!(env!("OUT_DIR"), "/logit_rows.cubin")),
            Self::LowRankUpdatedLinearRows => include_bytes!(concat!(
                env!("OUT_DIR"),
                "/low_rank_updated_linear_rows.cubin"
            )),
            Self::RmsNormRows => include_bytes!(concat!(env!("OUT_DIR"), "/rms_norm_rows.cubin")),
            Self::RotateHeads => include_bytes!(concat!(env!("OUT_DIR"), "/rotate_heads.cubin")),
            Self::SigmoidGateElements => {
                include_bytes!(concat!(env!("OUT_DIR"), "/sigmoid_gate_elements.cubin"))
            }
            Self::SwigluElements => {
                include_bytes!(concat!(env!("OUT_DIR"), "/swiglu_elements.cubin"))
            }
            Self::WriteKeyValueSlots => {
                include_bytes!(concat!(env!("OUT_DIR"), "/write_key_value_slots.cubin"))
            }
        }
    }

    #[must_use]
    pub const fn function_name(self) -> &'static CStr {
        match self {
            Self::AddElements => c"add_elements",
            Self::AttendHeads => c"attend_heads",
            Self::CausalConvolveChannels => c"causal_convolve_channels",
            Self::F32AffineRows => c"f32_affine_rows",
            Self::F32LayerNormRows => c"f32_layer_norm_rows",
            Self::F32WeightLogitRows => c"f32_weight_logit_rows",
            Self::GatedDeltaRuleHeads => c"gated_delta_rule_heads",
            Self::GatedRmsNormRows => c"gated_rms_norm_rows",
            Self::GatherEmbeddingRows => c"gather_embedding_rows",
            Self::GatherF32EmbeddingRows => c"gather_f32_embedding_rows",
            Self::L2NormalizeRows => c"l2_normalize_rows",
            Self::LayerNormRows => c"layer_norm_rows",
            Self::LinearRows => c"linear_rows",
            Self::LogitRows => c"logit_rows",
            Self::LowRankUpdatedLinearRows => c"low_rank_updated_linear_rows",
            Self::RmsNormRows => c"rms_norm_rows",
            Self::RotateHeads => c"rotate_heads",
            Self::SigmoidGateElements => c"sigmoid_gate_elements",
            Self::SwigluElements => c"swiglu_elements",
            Self::WriteKeyValueSlots => c"write_key_value_slots",
        }
    }

    #[must_use]
    pub const fn ordinal(self) -> usize {
        match self {
            Self::AddElements => 0,
            Self::AttendHeads => 1,
            Self::CausalConvolveChannels => 2,
            Self::F32AffineRows => 3,
            Self::F32LayerNormRows => 4,
            Self::F32WeightLogitRows => 5,
            Self::GatedDeltaRuleHeads => 6,
            Self::GatedRmsNormRows => 7,
            Self::GatherEmbeddingRows => 8,
            Self::GatherF32EmbeddingRows => 9,
            Self::L2NormalizeRows => 10,
            Self::LayerNormRows => 11,
            Self::LinearRows => 12,
            Self::LogitRows => 13,
            Self::LowRankUpdatedLinearRows => 14,
            Self::RmsNormRows => 15,
            Self::RotateHeads => 16,
            Self::SigmoidGateElements => 17,
            Self::SwigluElements => 18,
            Self::WriteKeyValueSlots => 19,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CudaKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            CudaKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
