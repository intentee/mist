use std::ffi::CStr;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaKernel {
    AddElements,
    AttendHeads,
    CausalConvolveChannels,
    F32WeightLogitRows,
    GatedDeltaRuleHeads,
    GatedRmsNormRows,
    GatherEmbeddingRows,
    GatherF32EmbeddingRows,
    L2NormalizeRows,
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
    pub const fn all() -> [Self; 17] {
        [
            Self::AddElements,
            Self::AttendHeads,
            Self::CausalConvolveChannels,
            Self::F32WeightLogitRows,
            Self::GatedDeltaRuleHeads,
            Self::GatedRmsNormRows,
            Self::GatherEmbeddingRows,
            Self::GatherF32EmbeddingRows,
            Self::L2NormalizeRows,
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
            Self::GatedDeltaRuleHeads => {
                include_bytes!(concat!(env!("OUT_DIR"), "/gated_delta_rule_heads.cubin"))
            }
            Self::GatedRmsNormRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/gated_rms_norm_rows.cubin"))
            }
            Self::GatherEmbeddingRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/gather_embedding_rows.cubin"))
            }
            Self::L2NormalizeRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/l2_normalize_rows.cubin"))
            }
            Self::F32WeightLogitRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/f32_weight_logit_rows.cubin"))
            }
            Self::GatherF32EmbeddingRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/gather_f32_embedding_rows.cubin"))
            }
            Self::LinearRows => include_bytes!(concat!(env!("OUT_DIR"), "/linear_rows.cubin")),
            Self::LogitRows => include_bytes!(concat!(env!("OUT_DIR"), "/logit_rows.cubin")),
            Self::LowRankUpdatedLinearRows => {
                include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/low_rank_updated_linear_rows.cubin"
                ))
            }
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
            Self::GatedDeltaRuleHeads => c"gated_delta_rule_heads",
            Self::GatedRmsNormRows => c"gated_rms_norm_rows",
            Self::GatherEmbeddingRows => c"gather_embedding_rows",
            Self::L2NormalizeRows => c"l2_normalize_rows",
            Self::F32WeightLogitRows => c"f32_weight_logit_rows",
            Self::GatherF32EmbeddingRows => c"gather_f32_embedding_rows",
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
    pub const fn position(self) -> usize {
        match self {
            Self::AddElements => 0,
            Self::AttendHeads => 1,
            Self::CausalConvolveChannels => 2,
            Self::F32WeightLogitRows => 3,
            Self::GatedDeltaRuleHeads => 4,
            Self::GatedRmsNormRows => 5,
            Self::GatherEmbeddingRows => 6,
            Self::GatherF32EmbeddingRows => 7,
            Self::L2NormalizeRows => 8,
            Self::LinearRows => 9,
            Self::LogitRows => 10,
            Self::LowRankUpdatedLinearRows => 11,
            Self::RmsNormRows => 12,
            Self::RotateHeads => 13,
            Self::SigmoidGateElements => 14,
            Self::SwigluElements => 15,
            Self::WriteKeyValueSlots => 16,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CudaKernel;

    #[test]
    fn every_kernel_sits_at_its_position_in_the_kernel_list() {
        assert!(
            CudaKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.position() == index)
        );
    }
}
