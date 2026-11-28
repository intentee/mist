use std::ffi::CStr;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaKernel {
    AddRmsNormRows,
    AttendHeads,
    CausalConvolveChannels,
    CombineExpertOutputs,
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
    GroupExpertAssignments,
    HighestVocabularyLogitRows,
    L2NormalizeRows,
    LayerNormRows,
    LinearRowTiles,
    LinearRows,
    LogitRowTiles,
    LogitRows,
    LowRankUpdatedLinearRowTiles,
    LowRankUpdatedLinearRows,
    Nvfp4ExpertLinearRowTiles,
    Nvfp4ExpertLinearRows,
    Nvfp4LinearRowTiles,
    Nvfp4LinearRows,
    RmsNormRows,
    RotateHeads,
    RouteTokens,
    SigmoidGateElements,
    SwigluElements,
    WriteKvCells,
}

impl CudaKernel {
    #[must_use]
    pub const fn all() -> [Self; 34] {
        [
            Self::AddRmsNormRows,
            Self::AttendHeads,
            Self::CausalConvolveChannels,
            Self::CombineExpertOutputs,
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
            Self::GroupExpertAssignments,
            Self::HighestVocabularyLogitRows,
            Self::L2NormalizeRows,
            Self::LayerNormRows,
            Self::LinearRowTiles,
            Self::LinearRows,
            Self::LogitRowTiles,
            Self::LogitRows,
            Self::LowRankUpdatedLinearRowTiles,
            Self::LowRankUpdatedLinearRows,
            Self::Nvfp4ExpertLinearRowTiles,
            Self::Nvfp4ExpertLinearRows,
            Self::Nvfp4LinearRowTiles,
            Self::Nvfp4LinearRows,
            Self::RmsNormRows,
            Self::RotateHeads,
            Self::RouteTokens,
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
            Self::AddRmsNormRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/add_rms_norm_rows.cubin"))
            }
            Self::RouteTokens => include_bytes!(concat!(env!("OUT_DIR"), "/route_tokens.cubin")),
            Self::Nvfp4ExpertLinearRowTiles => include_bytes!(concat!(
                env!("OUT_DIR"),
                "/nvfp4_expert_linear_row_tiles.cubin"
            )),
            Self::Nvfp4ExpertLinearRows => {
                include_bytes!(concat!(env!("OUT_DIR"), "/nvfp4_expert_linear_rows.cubin"))
            }
            Self::GroupExpertAssignments => {
                include_bytes!(concat!(env!("OUT_DIR"), "/group_expert_assignments.cubin"))
            }
            Self::CombineExpertOutputs => {
                include_bytes!(concat!(env!("OUT_DIR"), "/combine_expert_outputs.cubin"))
            }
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
            Self::AddRmsNormRows => c"add_rms_norm_rows",
            Self::RouteTokens => c"route_tokens",
            Self::Nvfp4ExpertLinearRowTiles => c"nvfp4_expert_linear_row_tiles",
            Self::Nvfp4ExpertLinearRows => c"nvfp4_expert_linear_rows",
            Self::GroupExpertAssignments => c"group_expert_assignments",
            Self::CombineExpertOutputs => c"combine_expert_outputs",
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
            Self::AddRmsNormRows => 0,
            Self::AttendHeads => 1,
            Self::CausalConvolveChannels => 2,
            Self::CombineExpertOutputs => 3,
            Self::DeriveDeltaRuleTokenGates => 4,
            Self::F32AffineRowTiles => 5,
            Self::F32AffineRows => 6,
            Self::F32LayerNormRows => 7,
            Self::F32WeightLogitRowTiles => 8,
            Self::F32WeightLogitRows => 9,
            Self::GatedDeltaRuleHeads => 10,
            Self::GatedRmsNormRows => 11,
            Self::GatherEmbeddingRows => 12,
            Self::GatherF32EmbeddingRows => 13,
            Self::GroupExpertAssignments => 14,
            Self::HighestVocabularyLogitRows => 15,
            Self::L2NormalizeRows => 16,
            Self::LayerNormRows => 17,
            Self::LinearRowTiles => 18,
            Self::LinearRows => 19,
            Self::LogitRowTiles => 20,
            Self::LogitRows => 21,
            Self::LowRankUpdatedLinearRowTiles => 22,
            Self::LowRankUpdatedLinearRows => 23,
            Self::Nvfp4ExpertLinearRowTiles => 24,
            Self::Nvfp4ExpertLinearRows => 25,
            Self::Nvfp4LinearRowTiles => 26,
            Self::Nvfp4LinearRows => 27,
            Self::RmsNormRows => 28,
            Self::RotateHeads => 29,
            Self::RouteTokens => 30,
            Self::SigmoidGateElements => 31,
            Self::SwigluElements => 32,
            Self::WriteKvCells => 33,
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
