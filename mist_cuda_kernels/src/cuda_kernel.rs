use std::ffi::CStr;

use crate::kernel_dynamic_shared_memory::KernelDynamicSharedMemory;

macro_rules! kernel_cubin {
    ($kernel_name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $kernel_name, ".cubin"))
    };
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaKernel {
    AddRmsNormAndQuantizeFp8E4m3Rows,
    AddRmsNormAndQuantizeNvfp4Rows,
    AddRmsNormRows,
    AttendHeadsOverBf16KvCells,
    AttendHeadsOverFp8E4m3KvCells,
    CombineExpertOutputs,
    ConvolveChannelsAndDeriveTokenGates,
    DeriveRotaryCosinesAndSines,
    F32AffineRowTiles,
    F32AffineRows,
    F32LayerNormRows,
    F32WeightLogitRowTiles,
    F32WeightLogitRows,
    Fp8E4m3LinearMmaShortTiles,
    Fp8E4m3LinearMmaRowGridTiles,
    Fp8E4m3LinearMmaTallTiles,
    GatedDeltaRuleHeads,
    GatedDeltaRuleHeadsOfOneNewTokenPerSequence,
    GatedRmsNormRows,
    GatherEmbeddingRows,
    GatherF32EmbeddingRows,
    GroupExpertAssignments,
    HighestVocabularyLogitRows,
    LayerNormRows,
    LinearMmaShortTiles,
    LinearMmaRowGridTiles,
    LinearMmaTallTiles,
    LogitMmaShortTiles,
    LogitMmaRowGridTiles,
    LogitMmaTallTiles,
    LowRankUpdatedLinearRowTiles,
    LowRankUpdatedLinearRows,
    NormalizeAndRotateAttentionHeads,
    NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients,
    Nvfp4ExpertLinearMmaTiles,
    Nvfp4ExpertLinearMmaTilesGatheringTokenRows,
    Nvfp4LinearMmaShortTiles,
    Nvfp4LinearMmaRowGridTiles,
    Nvfp4LinearMmaTallTiles,
    QuantizeFp8E4m3TokenRows,
    QuantizeNvfp4GroupedRows,
    QuantizeNvfp4TokenRows,
    RmsNormRows,
    RouteTokens,
    SplitOutputLinearMmaShortTiles,
    SplitOutputLinearMmaRowGridTiles,
    SplitOutputLinearMmaTallTiles,
    SigmoidGateElements,
    SwigluRows,
    WriteBf16KvCells,
    WriteFp8E4m3KvCells,
}

impl CudaKernel {
    #[must_use]
    pub const fn all() -> [Self; 51] {
        [
            Self::AddRmsNormAndQuantizeFp8E4m3Rows,
            Self::AddRmsNormAndQuantizeNvfp4Rows,
            Self::AddRmsNormRows,
            Self::AttendHeadsOverBf16KvCells,
            Self::AttendHeadsOverFp8E4m3KvCells,
            Self::CombineExpertOutputs,
            Self::ConvolveChannelsAndDeriveTokenGates,
            Self::DeriveRotaryCosinesAndSines,
            Self::F32AffineRowTiles,
            Self::F32AffineRows,
            Self::F32LayerNormRows,
            Self::F32WeightLogitRowTiles,
            Self::F32WeightLogitRows,
            Self::Fp8E4m3LinearMmaShortTiles,
            Self::Fp8E4m3LinearMmaRowGridTiles,
            Self::Fp8E4m3LinearMmaTallTiles,
            Self::GatedDeltaRuleHeads,
            Self::GatedDeltaRuleHeadsOfOneNewTokenPerSequence,
            Self::GatedRmsNormRows,
            Self::GatherEmbeddingRows,
            Self::GatherF32EmbeddingRows,
            Self::GroupExpertAssignments,
            Self::HighestVocabularyLogitRows,
            Self::LayerNormRows,
            Self::LinearMmaShortTiles,
            Self::LinearMmaRowGridTiles,
            Self::LinearMmaTallTiles,
            Self::LogitMmaShortTiles,
            Self::LogitMmaRowGridTiles,
            Self::LogitMmaTallTiles,
            Self::LowRankUpdatedLinearRowTiles,
            Self::LowRankUpdatedLinearRows,
            Self::NormalizeAndRotateAttentionHeads,
            Self::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients,
            Self::Nvfp4ExpertLinearMmaTiles,
            Self::Nvfp4ExpertLinearMmaTilesGatheringTokenRows,
            Self::Nvfp4LinearMmaShortTiles,
            Self::Nvfp4LinearMmaRowGridTiles,
            Self::Nvfp4LinearMmaTallTiles,
            Self::QuantizeFp8E4m3TokenRows,
            Self::QuantizeNvfp4GroupedRows,
            Self::QuantizeNvfp4TokenRows,
            Self::RmsNormRows,
            Self::RouteTokens,
            Self::SplitOutputLinearMmaShortTiles,
            Self::SplitOutputLinearMmaRowGridTiles,
            Self::SplitOutputLinearMmaTallTiles,
            Self::SigmoidGateElements,
            Self::SwigluRows,
            Self::WriteBf16KvCells,
            Self::WriteFp8E4m3KvCells,
        ]
    }

    #[must_use]
    pub const fn clang_compilation_database() -> &'static str {
        include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"))
    }

    #[must_use]
    pub const fn cubin(self) -> &'static [u8] {
        match self {
            Self::AddRmsNormAndQuantizeFp8E4m3Rows => {
                kernel_cubin!("add_rms_norm_and_quantize_fp8_e4m3_rows")
            }
            Self::AddRmsNormAndQuantizeNvfp4Rows => {
                kernel_cubin!("add_rms_norm_and_quantize_nvfp4_rows")
            }
            Self::AddRmsNormRows => kernel_cubin!("add_rms_norm_rows"),
            Self::AttendHeadsOverBf16KvCells => kernel_cubin!("attend_heads_over_bf16_kv_cells"),
            Self::AttendHeadsOverFp8E4m3KvCells => {
                kernel_cubin!("attend_heads_over_fp8_e4m3_kv_cells")
            }
            Self::CombineExpertOutputs => kernel_cubin!("combine_expert_outputs"),
            Self::ConvolveChannelsAndDeriveTokenGates => {
                kernel_cubin!("convolve_channels_and_derive_token_gates")
            }
            Self::DeriveRotaryCosinesAndSines => kernel_cubin!("derive_rotary_cosines_and_sines"),
            Self::F32AffineRowTiles => kernel_cubin!("f32_affine_row_tiles"),
            Self::F32AffineRows => kernel_cubin!("f32_affine_rows"),
            Self::F32LayerNormRows => kernel_cubin!("f32_layer_norm_rows"),
            Self::F32WeightLogitRowTiles => kernel_cubin!("f32_weight_logit_row_tiles"),
            Self::F32WeightLogitRows => kernel_cubin!("f32_weight_logit_rows"),
            Self::Fp8E4m3LinearMmaShortTiles => kernel_cubin!("fp8_e4m3_linear_mma_short_tiles"),
            Self::Fp8E4m3LinearMmaRowGridTiles => {
                kernel_cubin!("fp8_e4m3_linear_mma_row_grid_tiles")
            }
            Self::Fp8E4m3LinearMmaTallTiles => kernel_cubin!("fp8_e4m3_linear_mma_tall_tiles"),
            Self::GatedDeltaRuleHeads => kernel_cubin!("gated_delta_rule_heads"),
            Self::GatedDeltaRuleHeadsOfOneNewTokenPerSequence => {
                kernel_cubin!("gated_delta_rule_heads_of_one_new_token_per_sequence")
            }
            Self::GatedRmsNormRows => kernel_cubin!("gated_rms_norm_rows"),
            Self::GatherEmbeddingRows => kernel_cubin!("gather_embedding_rows"),
            Self::GatherF32EmbeddingRows => kernel_cubin!("gather_f32_embedding_rows"),
            Self::GroupExpertAssignments => kernel_cubin!("group_expert_assignments"),
            Self::HighestVocabularyLogitRows => kernel_cubin!("highest_vocabulary_logit_rows"),
            Self::LayerNormRows => kernel_cubin!("layer_norm_rows"),
            Self::LinearMmaShortTiles => kernel_cubin!("linear_mma_short_tiles"),
            Self::LinearMmaRowGridTiles => kernel_cubin!("linear_mma_row_grid_tiles"),
            Self::LinearMmaTallTiles => kernel_cubin!("linear_mma_tall_tiles"),
            Self::LogitMmaShortTiles => kernel_cubin!("logit_mma_short_tiles"),
            Self::LogitMmaRowGridTiles => kernel_cubin!("logit_mma_row_grid_tiles"),
            Self::LogitMmaTallTiles => kernel_cubin!("logit_mma_tall_tiles"),
            Self::LowRankUpdatedLinearRowTiles => {
                kernel_cubin!("low_rank_updated_linear_row_tiles")
            }
            Self::LowRankUpdatedLinearRows => kernel_cubin!("low_rank_updated_linear_rows"),
            Self::NormalizeAndRotateAttentionHeads => {
                kernel_cubin!("normalize_and_rotate_attention_heads")
            }
            Self::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients => {
                kernel_cubin!("normalize_delta_rule_heads_and_derive_chunk_coefficients")
            }
            Self::Nvfp4ExpertLinearMmaTiles => kernel_cubin!("nvfp4_expert_linear_mma_tiles"),
            Self::Nvfp4ExpertLinearMmaTilesGatheringTokenRows => {
                kernel_cubin!("nvfp4_expert_linear_mma_tiles_gathering_token_rows")
            }
            Self::Nvfp4LinearMmaShortTiles => kernel_cubin!("nvfp4_linear_mma_short_tiles"),
            Self::Nvfp4LinearMmaRowGridTiles => kernel_cubin!("nvfp4_linear_mma_row_grid_tiles"),
            Self::Nvfp4LinearMmaTallTiles => kernel_cubin!("nvfp4_linear_mma_tall_tiles"),
            Self::QuantizeFp8E4m3TokenRows => kernel_cubin!("quantize_fp8_e4m3_token_rows"),
            Self::QuantizeNvfp4GroupedRows => kernel_cubin!("quantize_nvfp4_grouped_rows"),
            Self::QuantizeNvfp4TokenRows => kernel_cubin!("quantize_nvfp4_token_rows"),
            Self::RmsNormRows => kernel_cubin!("rms_norm_rows"),

            Self::RouteTokens => kernel_cubin!("route_tokens"),
            Self::SplitOutputLinearMmaShortTiles => {
                kernel_cubin!("split_output_linear_mma_short_tiles")
            }
            Self::SplitOutputLinearMmaRowGridTiles => {
                kernel_cubin!("split_output_linear_mma_row_grid_tiles")
            }
            Self::SplitOutputLinearMmaTallTiles => {
                kernel_cubin!("split_output_linear_mma_tall_tiles")
            }
            Self::SigmoidGateElements => kernel_cubin!("sigmoid_gate_elements"),
            Self::SwigluRows => kernel_cubin!("swiglu_rows"),
            Self::WriteBf16KvCells => kernel_cubin!("write_bf16_kv_cells"),
            Self::WriteFp8E4m3KvCells => kernel_cubin!("write_fp8_e4m3_kv_cells"),
        }
    }

    #[must_use]
    pub const fn dynamic_shared_memory(self) -> KernelDynamicSharedMemory {
        if matches!(
            self,
            Self::AttendHeadsOverBf16KvCells
                | Self::AttendHeadsOverFp8E4m3KvCells
                | Self::LinearMmaRowGridTiles
                | Self::LogitMmaRowGridTiles
                | Self::Nvfp4LinearMmaRowGridTiles
                | Self::Fp8E4m3LinearMmaRowGridTiles
                | Self::SplitOutputLinearMmaRowGridTiles
        ) {
            KernelDynamicSharedMemory::SizedByModuleSymbol
        } else {
            KernelDynamicSharedMemory::Unused
        }
    }

    #[must_use]
    pub const fn function_name(self) -> &'static CStr {
        match self {
            Self::AddRmsNormAndQuantizeFp8E4m3Rows => c"add_rms_norm_and_quantize_fp8_e4m3_rows",
            Self::AddRmsNormAndQuantizeNvfp4Rows => c"add_rms_norm_and_quantize_nvfp4_rows",
            Self::AddRmsNormRows => c"add_rms_norm_rows",
            Self::AttendHeadsOverBf16KvCells => c"attend_heads_over_bf16_kv_cells",
            Self::AttendHeadsOverFp8E4m3KvCells => c"attend_heads_over_fp8_e4m3_kv_cells",
            Self::CombineExpertOutputs => c"combine_expert_outputs",
            Self::ConvolveChannelsAndDeriveTokenGates => {
                c"convolve_channels_and_derive_token_gates"
            }
            Self::DeriveRotaryCosinesAndSines => c"derive_rotary_cosines_and_sines",
            Self::F32AffineRowTiles => c"f32_affine_row_tiles",
            Self::F32AffineRows => c"f32_affine_rows",
            Self::F32LayerNormRows => c"f32_layer_norm_rows",
            Self::F32WeightLogitRowTiles => c"f32_weight_logit_row_tiles",
            Self::F32WeightLogitRows => c"f32_weight_logit_rows",
            Self::Fp8E4m3LinearMmaShortTiles => c"fp8_e4m3_linear_mma_short_tiles",
            Self::Fp8E4m3LinearMmaRowGridTiles => c"fp8_e4m3_linear_mma_row_grid_tiles",
            Self::Fp8E4m3LinearMmaTallTiles => c"fp8_e4m3_linear_mma_tall_tiles",
            Self::GatedDeltaRuleHeads => c"gated_delta_rule_heads",
            Self::GatedDeltaRuleHeadsOfOneNewTokenPerSequence => {
                c"gated_delta_rule_heads_of_one_new_token_per_sequence"
            }
            Self::GatedRmsNormRows => c"gated_rms_norm_rows",
            Self::GatherEmbeddingRows => c"gather_embedding_rows",
            Self::GatherF32EmbeddingRows => c"gather_f32_embedding_rows",
            Self::GroupExpertAssignments => c"group_expert_assignments",
            Self::HighestVocabularyLogitRows => c"highest_vocabulary_logit_rows",
            Self::LayerNormRows => c"layer_norm_rows",
            Self::LinearMmaShortTiles => c"linear_mma_short_tiles",
            Self::LinearMmaRowGridTiles => c"linear_mma_row_grid_tiles",
            Self::LinearMmaTallTiles => c"linear_mma_tall_tiles",
            Self::LogitMmaShortTiles => c"logit_mma_short_tiles",
            Self::LogitMmaRowGridTiles => c"logit_mma_row_grid_tiles",
            Self::LogitMmaTallTiles => c"logit_mma_tall_tiles",
            Self::LowRankUpdatedLinearRowTiles => c"low_rank_updated_linear_row_tiles",
            Self::LowRankUpdatedLinearRows => c"low_rank_updated_linear_rows",
            Self::NormalizeAndRotateAttentionHeads => c"normalize_and_rotate_attention_heads",
            Self::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients => {
                c"normalize_delta_rule_heads_and_derive_chunk_coefficients"
            }
            Self::Nvfp4ExpertLinearMmaTiles => c"nvfp4_expert_linear_mma_tiles",
            Self::Nvfp4ExpertLinearMmaTilesGatheringTokenRows => {
                c"nvfp4_expert_linear_mma_tiles_gathering_token_rows"
            }
            Self::Nvfp4LinearMmaShortTiles => c"nvfp4_linear_mma_short_tiles",
            Self::Nvfp4LinearMmaRowGridTiles => c"nvfp4_linear_mma_row_grid_tiles",
            Self::Nvfp4LinearMmaTallTiles => c"nvfp4_linear_mma_tall_tiles",
            Self::QuantizeFp8E4m3TokenRows => c"quantize_fp8_e4m3_token_rows",
            Self::QuantizeNvfp4GroupedRows => c"quantize_nvfp4_grouped_rows",
            Self::QuantizeNvfp4TokenRows => c"quantize_nvfp4_token_rows",
            Self::RmsNormRows => c"rms_norm_rows",

            Self::RouteTokens => c"route_tokens",
            Self::SplitOutputLinearMmaShortTiles => c"split_output_linear_mma_short_tiles",
            Self::SplitOutputLinearMmaRowGridTiles => c"split_output_linear_mma_row_grid_tiles",
            Self::SplitOutputLinearMmaTallTiles => c"split_output_linear_mma_tall_tiles",
            Self::SigmoidGateElements => c"sigmoid_gate_elements",
            Self::SwigluRows => c"swiglu_rows",
            Self::WriteBf16KvCells => c"write_bf16_kv_cells",
            Self::WriteFp8E4m3KvCells => c"write_fp8_e4m3_kv_cells",
        }
    }

    #[must_use]
    pub const fn ordinal(self) -> usize {
        match self {
            Self::AddRmsNormAndQuantizeFp8E4m3Rows => 0,
            Self::AddRmsNormAndQuantizeNvfp4Rows => 1,
            Self::AddRmsNormRows => 2,
            Self::AttendHeadsOverBf16KvCells => 3,
            Self::AttendHeadsOverFp8E4m3KvCells => 4,
            Self::CombineExpertOutputs => 5,
            Self::ConvolveChannelsAndDeriveTokenGates => 6,
            Self::DeriveRotaryCosinesAndSines => 7,
            Self::F32AffineRowTiles => 8,
            Self::F32AffineRows => 9,
            Self::F32LayerNormRows => 10,
            Self::F32WeightLogitRowTiles => 11,
            Self::F32WeightLogitRows => 12,
            Self::Fp8E4m3LinearMmaShortTiles => 13,
            Self::Fp8E4m3LinearMmaRowGridTiles => 14,
            Self::Fp8E4m3LinearMmaTallTiles => 15,
            Self::GatedDeltaRuleHeads => 16,
            Self::GatedDeltaRuleHeadsOfOneNewTokenPerSequence => 17,
            Self::GatedRmsNormRows => 18,
            Self::GatherEmbeddingRows => 19,
            Self::GatherF32EmbeddingRows => 20,
            Self::GroupExpertAssignments => 21,
            Self::HighestVocabularyLogitRows => 22,
            Self::LayerNormRows => 23,
            Self::LinearMmaShortTiles => 24,
            Self::LinearMmaRowGridTiles => 25,
            Self::LinearMmaTallTiles => 26,
            Self::LogitMmaShortTiles => 27,
            Self::LogitMmaRowGridTiles => 28,
            Self::LogitMmaTallTiles => 29,
            Self::LowRankUpdatedLinearRowTiles => 30,
            Self::LowRankUpdatedLinearRows => 31,
            Self::NormalizeAndRotateAttentionHeads => 32,
            Self::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients => 33,
            Self::Nvfp4ExpertLinearMmaTiles => 34,
            Self::Nvfp4ExpertLinearMmaTilesGatheringTokenRows => 35,
            Self::Nvfp4LinearMmaShortTiles => 36,
            Self::Nvfp4LinearMmaRowGridTiles => 37,
            Self::Nvfp4LinearMmaTallTiles => 38,
            Self::QuantizeFp8E4m3TokenRows => 39,
            Self::QuantizeNvfp4GroupedRows => 40,
            Self::QuantizeNvfp4TokenRows => 41,
            Self::RmsNormRows => 42,
            Self::RouteTokens => 43,
            Self::SplitOutputLinearMmaShortTiles => 44,
            Self::SplitOutputLinearMmaRowGridTiles => 45,
            Self::SplitOutputLinearMmaTallTiles => 46,
            Self::SigmoidGateElements => 47,
            Self::SwigluRows => 48,
            Self::WriteBf16KvCells => 49,
            Self::WriteFp8E4m3KvCells => 50,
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
