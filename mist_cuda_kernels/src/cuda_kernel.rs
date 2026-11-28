use std::ffi::CStr;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaKernel {
    AddElements,
    AttendHeads,
    CausalConvolveChannels,
    DeriveDeltaRuleTokenGates,
    F32AffineRowTiles,
    F32AffineRows,
    F32LayerNormRows,
    F32WeightLogitRowTiles,
    F32WeightLogitRows,
    GatedDeltaRuleHeads,
    GatedRmsNormRows,
    GatherEmbeddingRows,
    GatherF32EmbeddingRows,
    HighestVocabularyLogitRows,
    L2NormalizeRows,
    LayerNormRows,
    LinearRowTiles,
    LinearRows,
    LogitRowTiles,
    LogitRows,
    LowRankUpdatedLinearRowTiles,
    LowRankUpdatedLinearRows,
    Nvfp4LinearRowTiles,
    Nvfp4LinearRows,
    RmsNormRows,
    RotateHeads,
    SigmoidGateElements,
    SwigluElements,
    WriteKvCells,
}

impl CudaKernel {
    #[must_use]
    pub const fn all() -> [Self; 29] {
        [
            Self::AddElements,
            Self::AttendHeads,
            Self::CausalConvolveChannels,
            Self::DeriveDeltaRuleTokenGates,
            Self::F32AffineRowTiles,
            Self::F32AffineRows,
            Self::F32LayerNormRows,
            Self::F32WeightLogitRowTiles,
            Self::F32WeightLogitRows,
            Self::GatedDeltaRuleHeads,
            Self::GatedRmsNormRows,
            Self::GatherEmbeddingRows,
            Self::GatherF32EmbeddingRows,
            Self::HighestVocabularyLogitRows,
            Self::L2NormalizeRows,
            Self::LayerNormRows,
            Self::LinearRowTiles,
            Self::LinearRows,
            Self::LogitRowTiles,
            Self::LogitRows,
            Self::LowRankUpdatedLinearRowTiles,
            Self::LowRankUpdatedLinearRows,
            Self::Nvfp4LinearRowTiles,
            Self::Nvfp4LinearRows,
            Self::RmsNormRows,
            Self::RotateHeads,
            Self::SigmoidGateElements,
            Self::SwigluElements,
            Self::WriteKvCells,
        ]
    }

    #[must_use]
    pub const fn clang_compilation_database() -> &'static str {
        include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"))
    }

    #[must_use]
    pub const fn cubin(self) -> &'static [u8] {
        match self {
            Self::AddElements => include_bytes!(concat!(env!("OUT_DIR"), "/add_elements.cubin")),
            Self::AttendHeads => include_bytes!(concat!(env!("OUT_DIR"), "/attend_heads.cubin")),
            Self::CausalConvolveChannels => {
                include_bytes!(concat!(env!("OUT_DIR"), "/causal_convolve_channels.cubin"))
            }
            Self::DeriveDeltaRuleTokenGates => {
                include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/derive_delta_rule_token_gates.cubin"
                ))
            }
            Self::F32AffineRowTiles => {
                include_bytes!(concat!(env!("OUT_DIR"), "/f32_affine_row_tiles.cubin"))
            }
            Self::F32AffineRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/f32_affine_rows.cubin"))
            }
            Self::F32LayerNormRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/f32_layer_norm_rows.cubin"))
            }
            Self::F32WeightLogitRowTiles => include_bytes!(concat!(
                env!("OUT_DIR"),
                "/f32_weight_logit_row_tiles.cubin"
            )),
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
            Self::HighestVocabularyLogitRows => {
                include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/highest_vocabulary_logit_rows.cubin"
                ))
            }
            Self::L2NormalizeRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/l2_normalize_rows.cubin"))
            }
            Self::LayerNormRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/layer_norm_rows.cubin"))
            }
            Self::LinearRowTiles => {
                include_bytes!(concat!(env!("OUT_DIR"), "/linear_row_tiles.cubin"))
            }
            Self::LinearRows => include_bytes!(concat!(env!("OUT_DIR"), "/linear_rows.cubin")),
            Self::LogitRowTiles => {
                include_bytes!(concat!(env!("OUT_DIR"), "/logit_row_tiles.cubin"))
            }
            Self::LogitRows => include_bytes!(concat!(env!("OUT_DIR"), "/logit_rows.cubin")),
            Self::LowRankUpdatedLinearRowTiles => include_bytes!(concat!(
                env!("OUT_DIR"),
                "/low_rank_updated_linear_row_tiles.cubin"
            )),
            Self::LowRankUpdatedLinearRows => include_bytes!(concat!(
                env!("OUT_DIR"),
                "/low_rank_updated_linear_rows.cubin"
            )),
            Self::Nvfp4LinearRowTiles => {
                include_bytes!(concat!(env!("OUT_DIR"), "/nvfp4_linear_row_tiles.cubin"))
            }
            Self::Nvfp4LinearRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/nvfp4_linear_rows.cubin"))
            }
            Self::RmsNormRows => include_bytes!(concat!(env!("OUT_DIR"), "/rms_norm_rows.cubin")),
            Self::RotateHeads => include_bytes!(concat!(env!("OUT_DIR"), "/rotate_heads.cubin")),
            Self::SigmoidGateElements => {
                include_bytes!(concat!(env!("OUT_DIR"), "/sigmoid_gate_elements.cubin"))
            }
            Self::SwigluElements => {
                include_bytes!(concat!(env!("OUT_DIR"), "/swiglu_elements.cubin"))
            }
            Self::WriteKvCells => include_bytes!(concat!(env!("OUT_DIR"), "/write_kv_cells.cubin")),
        }
    }

    #[must_use]
    pub const fn function_name(self) -> &'static CStr {
        match self {
            Self::AddElements => c"add_elements",
            Self::AttendHeads => c"attend_heads",
            Self::CausalConvolveChannels => c"causal_convolve_channels",
            Self::DeriveDeltaRuleTokenGates => c"derive_delta_rule_token_gates",
            Self::F32AffineRowTiles => c"f32_affine_row_tiles",
            Self::F32AffineRows => c"f32_affine_rows",
            Self::F32LayerNormRows => c"f32_layer_norm_rows",
            Self::F32WeightLogitRowTiles => c"f32_weight_logit_row_tiles",
            Self::F32WeightLogitRows => c"f32_weight_logit_rows",
            Self::GatedDeltaRuleHeads => c"gated_delta_rule_heads",
            Self::GatedRmsNormRows => c"gated_rms_norm_rows",
            Self::GatherEmbeddingRows => c"gather_embedding_rows",
            Self::GatherF32EmbeddingRows => c"gather_f32_embedding_rows",
            Self::HighestVocabularyLogitRows => c"highest_vocabulary_logit_rows",
            Self::L2NormalizeRows => c"l2_normalize_rows",
            Self::LayerNormRows => c"layer_norm_rows",
            Self::LinearRowTiles => c"linear_row_tiles",
            Self::LinearRows => c"linear_rows",
            Self::LogitRowTiles => c"logit_row_tiles",
            Self::LogitRows => c"logit_rows",
            Self::LowRankUpdatedLinearRowTiles => c"low_rank_updated_linear_row_tiles",
            Self::LowRankUpdatedLinearRows => c"low_rank_updated_linear_rows",
            Self::Nvfp4LinearRowTiles => c"nvfp4_linear_row_tiles",
            Self::Nvfp4LinearRows => c"nvfp4_linear_rows",
            Self::RmsNormRows => c"rms_norm_rows",
            Self::RotateHeads => c"rotate_heads",
            Self::SigmoidGateElements => c"sigmoid_gate_elements",
            Self::SwigluElements => c"swiglu_elements",
            Self::WriteKvCells => c"write_kv_cells",
        }
    }

    #[must_use]
    pub const fn ordinal(self) -> usize {
        match self {
            Self::AddElements => 0,
            Self::AttendHeads => 1,
            Self::CausalConvolveChannels => 2,
            Self::DeriveDeltaRuleTokenGates => 3,
            Self::F32AffineRowTiles => 4,
            Self::F32AffineRows => 5,
            Self::F32LayerNormRows => 6,
            Self::F32WeightLogitRowTiles => 7,
            Self::F32WeightLogitRows => 8,
            Self::GatedDeltaRuleHeads => 9,
            Self::GatedRmsNormRows => 10,
            Self::GatherEmbeddingRows => 11,
            Self::GatherF32EmbeddingRows => 12,
            Self::HighestVocabularyLogitRows => 13,
            Self::L2NormalizeRows => 14,
            Self::LayerNormRows => 15,
            Self::LinearRowTiles => 16,
            Self::LinearRows => 17,
            Self::LogitRowTiles => 18,
            Self::LogitRows => 19,
            Self::LowRankUpdatedLinearRowTiles => 20,
            Self::LowRankUpdatedLinearRows => 21,
            Self::Nvfp4LinearRowTiles => 22,
            Self::Nvfp4LinearRows => 23,
            Self::RmsNormRows => 24,
            Self::RotateHeads => 25,
            Self::SigmoidGateElements => 26,
            Self::SwigluElements => 27,
            Self::WriteKvCells => 28,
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
