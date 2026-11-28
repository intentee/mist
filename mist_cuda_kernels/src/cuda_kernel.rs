use std::ffi::CStr;

macro_rules! kernel_cubin {
    ($kernel_name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $kernel_name, ".cubin"))
    };
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaKernel {
    AddRmsNormRows,
    AttendHeads,
    CombineExpertOutputs,
    ConvolveChannelsAndDeriveTokenGates,
    F32AffineRowTiles,
    F32AffineRows,
    F32LayerNormRows,
    F32WeightLogitRowTiles,
    F32WeightLogitRows,
    Fp8E4m3LinearRows,
    GatedDeltaRuleHeads,
    GatedRmsNormRows,
    GatherEmbeddingRows,
    GatherF32EmbeddingRows,
    GroupExpertAssignments,
    HighestVocabularyLogitRows,
    L2NormalizeHeads,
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
    QuantizeFp8E4m3TokenRows,
    RmsNormRows,
    RotateHeads,
    RouteTokens,
    SplitOutputLinearRowTiles,
    SplitOutputLinearRows,
    SigmoidGateElements,
    SwigluRows,
    WriteKvCells,
}

impl CudaKernel {
    #[must_use]
    pub const fn all() -> [Self; 37] {
        [
            Self::AddRmsNormRows,
            Self::AttendHeads,
            Self::CombineExpertOutputs,
            Self::ConvolveChannelsAndDeriveTokenGates,
            Self::F32AffineRowTiles,
            Self::F32AffineRows,
            Self::F32LayerNormRows,
            Self::F32WeightLogitRowTiles,
            Self::F32WeightLogitRows,
            Self::Fp8E4m3LinearRows,
            Self::GatedDeltaRuleHeads,
            Self::GatedRmsNormRows,
            Self::GatherEmbeddingRows,
            Self::GatherF32EmbeddingRows,
            Self::GroupExpertAssignments,
            Self::HighestVocabularyLogitRows,
            Self::L2NormalizeHeads,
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
            Self::QuantizeFp8E4m3TokenRows,
            Self::RmsNormRows,
            Self::RotateHeads,
            Self::RouteTokens,
            Self::SplitOutputLinearRowTiles,
            Self::SplitOutputLinearRows,
            Self::SigmoidGateElements,
            Self::SwigluRows,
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
            Self::AddRmsNormRows => kernel_cubin!("add_rms_norm_rows"),
            Self::RouteTokens => kernel_cubin!("route_tokens"),
            Self::SplitOutputLinearRowTiles => kernel_cubin!("split_output_linear_row_tiles"),
            Self::SplitOutputLinearRows => kernel_cubin!("split_output_linear_rows"),
            Self::Nvfp4ExpertLinearRowTiles => kernel_cubin!("nvfp4_expert_linear_row_tiles"),
            Self::Nvfp4ExpertLinearRows => kernel_cubin!("nvfp4_expert_linear_rows"),
            Self::GroupExpertAssignments => kernel_cubin!("group_expert_assignments"),
            Self::CombineExpertOutputs => kernel_cubin!("combine_expert_outputs"),
            Self::AttendHeads => kernel_cubin!("attend_heads"),
            Self::ConvolveChannelsAndDeriveTokenGates => {
                kernel_cubin!("convolve_channels_and_derive_token_gates")
            }
            Self::F32AffineRowTiles => kernel_cubin!("f32_affine_row_tiles"),
            Self::F32AffineRows => kernel_cubin!("f32_affine_rows"),
            Self::F32LayerNormRows => kernel_cubin!("f32_layer_norm_rows"),
            Self::F32WeightLogitRowTiles => kernel_cubin!("f32_weight_logit_row_tiles"),
            Self::F32WeightLogitRows => kernel_cubin!("f32_weight_logit_rows"),
            Self::Fp8E4m3LinearRows => kernel_cubin!("fp8_e4m3_linear_rows"),
            Self::GatedDeltaRuleHeads => kernel_cubin!("gated_delta_rule_heads"),
            Self::GatedRmsNormRows => kernel_cubin!("gated_rms_norm_rows"),
            Self::GatherEmbeddingRows => kernel_cubin!("gather_embedding_rows"),
            Self::GatherF32EmbeddingRows => kernel_cubin!("gather_f32_embedding_rows"),
            Self::HighestVocabularyLogitRows => kernel_cubin!("highest_vocabulary_logit_rows"),
            Self::L2NormalizeHeads => kernel_cubin!("l2_normalize_heads"),
            Self::LayerNormRows => kernel_cubin!("layer_norm_rows"),
            Self::LinearRowTiles => kernel_cubin!("linear_row_tiles"),
            Self::LinearRows => kernel_cubin!("linear_rows"),
            Self::LogitRowTiles => kernel_cubin!("logit_row_tiles"),
            Self::LogitRows => kernel_cubin!("logit_rows"),
            Self::LowRankUpdatedLinearRowTiles => {
                kernel_cubin!("low_rank_updated_linear_row_tiles")
            }
            Self::LowRankUpdatedLinearRows => kernel_cubin!("low_rank_updated_linear_rows"),
            Self::Nvfp4LinearRowTiles => kernel_cubin!("nvfp4_linear_row_tiles"),
            Self::Nvfp4LinearRows => kernel_cubin!("nvfp4_linear_rows"),
            Self::QuantizeFp8E4m3TokenRows => kernel_cubin!("quantize_fp8_e4m3_token_rows"),
            Self::RmsNormRows => kernel_cubin!("rms_norm_rows"),
            Self::RotateHeads => kernel_cubin!("rotate_heads"),
            Self::SigmoidGateElements => kernel_cubin!("sigmoid_gate_elements"),
            Self::SwigluRows => kernel_cubin!("swiglu_rows"),
            Self::WriteKvCells => kernel_cubin!("write_kv_cells"),
        }
    }

    #[must_use]
    pub const fn function_name(self) -> &'static CStr {
        match self {
            Self::AddRmsNormRows => c"add_rms_norm_rows",
            Self::RouteTokens => c"route_tokens",
            Self::SplitOutputLinearRowTiles => c"split_output_linear_row_tiles",
            Self::SplitOutputLinearRows => c"split_output_linear_rows",
            Self::Nvfp4ExpertLinearRowTiles => c"nvfp4_expert_linear_row_tiles",
            Self::Nvfp4ExpertLinearRows => c"nvfp4_expert_linear_rows",
            Self::GroupExpertAssignments => c"group_expert_assignments",
            Self::CombineExpertOutputs => c"combine_expert_outputs",
            Self::AttendHeads => c"attend_heads",
            Self::ConvolveChannelsAndDeriveTokenGates => {
                c"convolve_channels_and_derive_token_gates"
            }
            Self::F32AffineRowTiles => c"f32_affine_row_tiles",
            Self::F32AffineRows => c"f32_affine_rows",
            Self::F32LayerNormRows => c"f32_layer_norm_rows",
            Self::F32WeightLogitRowTiles => c"f32_weight_logit_row_tiles",
            Self::F32WeightLogitRows => c"f32_weight_logit_rows",
            Self::Fp8E4m3LinearRows => c"fp8_e4m3_linear_rows",
            Self::GatedDeltaRuleHeads => c"gated_delta_rule_heads",
            Self::GatedRmsNormRows => c"gated_rms_norm_rows",
            Self::GatherEmbeddingRows => c"gather_embedding_rows",
            Self::GatherF32EmbeddingRows => c"gather_f32_embedding_rows",
            Self::HighestVocabularyLogitRows => c"highest_vocabulary_logit_rows",
            Self::L2NormalizeHeads => c"l2_normalize_heads",
            Self::LayerNormRows => c"layer_norm_rows",
            Self::LinearRowTiles => c"linear_row_tiles",
            Self::LinearRows => c"linear_rows",
            Self::LogitRowTiles => c"logit_row_tiles",
            Self::LogitRows => c"logit_rows",
            Self::LowRankUpdatedLinearRowTiles => c"low_rank_updated_linear_row_tiles",
            Self::LowRankUpdatedLinearRows => c"low_rank_updated_linear_rows",
            Self::Nvfp4LinearRowTiles => c"nvfp4_linear_row_tiles",
            Self::Nvfp4LinearRows => c"nvfp4_linear_rows",
            Self::QuantizeFp8E4m3TokenRows => c"quantize_fp8_e4m3_token_rows",
            Self::RmsNormRows => c"rms_norm_rows",
            Self::RotateHeads => c"rotate_heads",
            Self::SigmoidGateElements => c"sigmoid_gate_elements",
            Self::SwigluRows => c"swiglu_rows",
            Self::WriteKvCells => c"write_kv_cells",
        }
    }

    #[must_use]
    pub const fn ordinal(self) -> usize {
        match self {
            Self::AddRmsNormRows => 0,
            Self::AttendHeads => 1,
            Self::CombineExpertOutputs => 2,
            Self::ConvolveChannelsAndDeriveTokenGates => 3,
            Self::F32AffineRowTiles => 4,
            Self::F32AffineRows => 5,
            Self::F32LayerNormRows => 6,
            Self::F32WeightLogitRowTiles => 7,
            Self::F32WeightLogitRows => 8,
            Self::Fp8E4m3LinearRows => 9,
            Self::GatedDeltaRuleHeads => 10,
            Self::GatedRmsNormRows => 11,
            Self::GatherEmbeddingRows => 12,
            Self::GatherF32EmbeddingRows => 13,
            Self::GroupExpertAssignments => 14,
            Self::HighestVocabularyLogitRows => 15,
            Self::L2NormalizeHeads => 16,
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
            Self::QuantizeFp8E4m3TokenRows => 28,
            Self::RmsNormRows => 29,
            Self::RotateHeads => 30,
            Self::RouteTokens => 31,
            Self::SplitOutputLinearRowTiles => 32,
            Self::SplitOutputLinearRows => 33,
            Self::SigmoidGateElements => 34,
            Self::SwigluRows => 35,
            Self::WriteKvCells => 36,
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
