use std::ffi::CStr;

use crate::kernel_dynamic_shared_memory::KernelDynamicSharedMemory;

macro_rules! kernel_cubins {
    ($kernel:expr, [$($variant:ident => $kernel_name:literal),* $(,)?]) => {
        match $kernel {
            $(CudaKernel::$variant => {
                include_bytes!(concat!(env!("OUT_DIR"), "/", $kernel_name, ".cubin"))
            })*
        }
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
    ConvolveDeltaNetInputsAndDeriveChunkCoefficientsOfOneNewTokenPerSequence,
    DeriveRotaryCosinesAndSines,
    F32AffineRowTiles,
    F32AffineRows,
    F32LayerNormRows,
    F32WeightLogitRowTiles,
    F32WeightLogitRows,
    Fp8E4m3LinearMmaShortTiles,
    Fp8E4m3LinearMmaRowGridTiles,
    Fp8E4m3LinearMmaTallTiles,
    Fp8E4m3SplitOutputLinearMmaShortTiles,
    Fp8E4m3SplitOutputLinearMmaRowGridTiles,
    Fp8E4m3SplitOutputLinearMmaTallTiles,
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
    PairedFp8E4m3AndBf16ProjectionsMmaShortTiles,
    PairedFp8E4m3AndBf16ProjectionsMmaRowGridTiles,
    PairedFp8E4m3AndBf16ProjectionsMmaTallTiles,
    QuantizeFp8E4m3TokenRows,
    QuantizeNvfp4TokenRows,
    RmsNormRows,
    RouteTokens,
    SplitOutputLinearMmaShortTiles,
    SplitOutputLinearMmaRowGridTiles,
    SplitOutputLinearMmaTallTiles,
    SigmoidGateElements,
    SwigluAndQuantizeNvfp4GroupedRows,
    SwigluAndQuantizeNvfp4Rows,
    SwigluRows,
    WriteBf16KvCells,
    WriteFp8E4m3KvCells,
    AccumulateRunningAbsoluteMaximumOfRows,
    AccumulateGptqBlockErrorsIntoPendingUpdates,
    AccumulateUpperTriangleOfColumnGram,
    FactorCholeskyDiagonalBlock,
    ScatterRows,
    SolveCholeskyPanel,
    SweepGptqColumnBlockToFp8E4m3,
    SweepGptqColumnBlockToNvfp4,
    UpdateCholeskyTrailingRows,
    RoundDoublesToFloats,
}

impl CudaKernel {
    #[must_use]
    pub const fn all() -> [Self; 69] {
        [
            Self::AddRmsNormAndQuantizeFp8E4m3Rows,
            Self::AddRmsNormAndQuantizeNvfp4Rows,
            Self::AddRmsNormRows,
            Self::AttendHeadsOverBf16KvCells,
            Self::AttendHeadsOverFp8E4m3KvCells,
            Self::CombineExpertOutputs,
            Self::ConvolveChannelsAndDeriveTokenGates,
            Self::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsOfOneNewTokenPerSequence,
            Self::DeriveRotaryCosinesAndSines,
            Self::F32AffineRowTiles,
            Self::F32AffineRows,
            Self::F32LayerNormRows,
            Self::F32WeightLogitRowTiles,
            Self::F32WeightLogitRows,
            Self::Fp8E4m3LinearMmaShortTiles,
            Self::Fp8E4m3LinearMmaRowGridTiles,
            Self::Fp8E4m3LinearMmaTallTiles,
            Self::Fp8E4m3SplitOutputLinearMmaShortTiles,
            Self::Fp8E4m3SplitOutputLinearMmaRowGridTiles,
            Self::Fp8E4m3SplitOutputLinearMmaTallTiles,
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
            Self::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTiles,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles,
            Self::QuantizeFp8E4m3TokenRows,
            Self::QuantizeNvfp4TokenRows,
            Self::RmsNormRows,
            Self::RouteTokens,
            Self::SplitOutputLinearMmaShortTiles,
            Self::SplitOutputLinearMmaRowGridTiles,
            Self::SplitOutputLinearMmaTallTiles,
            Self::SigmoidGateElements,
            Self::SwigluAndQuantizeNvfp4GroupedRows,
            Self::SwigluAndQuantizeNvfp4Rows,
            Self::SwigluRows,
            Self::WriteBf16KvCells,
            Self::WriteFp8E4m3KvCells,
            Self::AccumulateRunningAbsoluteMaximumOfRows,
            Self::AccumulateGptqBlockErrorsIntoPendingUpdates,
            Self::AccumulateUpperTriangleOfColumnGram,
            Self::FactorCholeskyDiagonalBlock,
            Self::ScatterRows,
            Self::SolveCholeskyPanel,
            Self::SweepGptqColumnBlockToFp8E4m3,
            Self::SweepGptqColumnBlockToNvfp4,
            Self::UpdateCholeskyTrailingRows,
            Self::RoundDoublesToFloats,
        ]
    }

    #[must_use]
    pub const fn clang_compilation_database() -> &'static str {
        include_str!(concat!(env!("OUT_DIR"), "/compile_commands.json"))
    }

    #[must_use]
    pub const fn cubin(self) -> &'static [u8] {
        kernel_cubins!(
            self,
            [
                AddRmsNormAndQuantizeFp8E4m3Rows => "add_rms_norm_and_quantize_fp8_e4m3_rows",
                AddRmsNormAndQuantizeNvfp4Rows => "add_rms_norm_and_quantize_nvfp4_rows",
                AddRmsNormRows => "add_rms_norm_rows",
                AttendHeadsOverBf16KvCells => "attend_heads_over_bf16_kv_cells",
                AttendHeadsOverFp8E4m3KvCells => "attend_heads_over_fp8_e4m3_kv_cells",
                CombineExpertOutputs => "combine_expert_outputs",
                ConvolveChannelsAndDeriveTokenGates => "convolve_channels_and_derive_token_gates",
                ConvolveDeltaNetInputsAndDeriveChunkCoefficientsOfOneNewTokenPerSequence => "convolve_delta_net_inputs_and_derive_chunk_coefficients_of_one_new_token_per_sequence",
                DeriveRotaryCosinesAndSines => "derive_rotary_cosines_and_sines",
                F32AffineRowTiles => "f32_affine_row_tiles",
                F32AffineRows => "f32_affine_rows",
                F32LayerNormRows => "f32_layer_norm_rows",
                F32WeightLogitRowTiles => "f32_weight_logit_row_tiles",
                F32WeightLogitRows => "f32_weight_logit_rows",
                Fp8E4m3LinearMmaShortTiles => "fp8_e4m3_linear_mma_short_tiles",
                Fp8E4m3LinearMmaRowGridTiles => "fp8_e4m3_linear_mma_row_grid_tiles",
                Fp8E4m3LinearMmaTallTiles => "fp8_e4m3_linear_mma_tall_tiles",
                Fp8E4m3SplitOutputLinearMmaShortTiles => "fp8_e4m3_split_output_linear_mma_short_tiles",
                Fp8E4m3SplitOutputLinearMmaRowGridTiles => "fp8_e4m3_split_output_linear_mma_row_grid_tiles",
                Fp8E4m3SplitOutputLinearMmaTallTiles => "fp8_e4m3_split_output_linear_mma_tall_tiles",
                GatedDeltaRuleHeads => "gated_delta_rule_heads",
                GatedDeltaRuleHeadsOfOneNewTokenPerSequence => "gated_delta_rule_heads_of_one_new_token_per_sequence",
                GatedRmsNormRows => "gated_rms_norm_rows",
                GatherEmbeddingRows => "gather_embedding_rows",
                GatherF32EmbeddingRows => "gather_f32_embedding_rows",
                GroupExpertAssignments => "group_expert_assignments",
                HighestVocabularyLogitRows => "highest_vocabulary_logit_rows",
                LayerNormRows => "layer_norm_rows",
                LinearMmaShortTiles => "linear_mma_short_tiles",
                LinearMmaRowGridTiles => "linear_mma_row_grid_tiles",
                LinearMmaTallTiles => "linear_mma_tall_tiles",
                LogitMmaShortTiles => "logit_mma_short_tiles",
                LogitMmaRowGridTiles => "logit_mma_row_grid_tiles",
                LogitMmaTallTiles => "logit_mma_tall_tiles",
                LowRankUpdatedLinearRowTiles => "low_rank_updated_linear_row_tiles",
                LowRankUpdatedLinearRows => "low_rank_updated_linear_rows",
                NormalizeAndRotateAttentionHeads => "normalize_and_rotate_attention_heads",
                NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients => "normalize_delta_rule_heads_and_derive_chunk_coefficients",
                Nvfp4ExpertLinearMmaTiles => "nvfp4_expert_linear_mma_tiles",
                Nvfp4ExpertLinearMmaTilesGatheringTokenRows => "nvfp4_expert_linear_mma_tiles_gathering_token_rows",
                Nvfp4LinearMmaShortTiles => "nvfp4_linear_mma_short_tiles",
                Nvfp4LinearMmaRowGridTiles => "nvfp4_linear_mma_row_grid_tiles",
                Nvfp4LinearMmaTallTiles => "nvfp4_linear_mma_tall_tiles",
                PairedFp8E4m3AndBf16ProjectionsMmaShortTiles => "paired_fp8_e4m3_and_bf16_projections_mma_short_tiles",
                PairedFp8E4m3AndBf16ProjectionsMmaRowGridTiles => "paired_fp8_e4m3_and_bf16_projections_mma_row_grid_tiles",
                PairedFp8E4m3AndBf16ProjectionsMmaTallTiles => "paired_fp8_e4m3_and_bf16_projections_mma_tall_tiles",
                QuantizeFp8E4m3TokenRows => "quantize_fp8_e4m3_token_rows",
                QuantizeNvfp4TokenRows => "quantize_nvfp4_token_rows",
                RmsNormRows => "rms_norm_rows",
                RouteTokens => "route_tokens",
                SplitOutputLinearMmaShortTiles => "split_output_linear_mma_short_tiles",
                SplitOutputLinearMmaRowGridTiles => "split_output_linear_mma_row_grid_tiles",
                SplitOutputLinearMmaTallTiles => "split_output_linear_mma_tall_tiles",
                SigmoidGateElements => "sigmoid_gate_elements",
                SwigluAndQuantizeNvfp4GroupedRows => "swiglu_and_quantize_nvfp4_grouped_rows",
                SwigluAndQuantizeNvfp4Rows => "swiglu_and_quantize_nvfp4_rows",
                SwigluRows => "swiglu_rows",
                WriteBf16KvCells => "write_bf16_kv_cells",
                WriteFp8E4m3KvCells => "write_fp8_e4m3_kv_cells",
                AccumulateRunningAbsoluteMaximumOfRows => "accumulate_running_absolute_maximum_of_rows",
                AccumulateGptqBlockErrorsIntoPendingUpdates => "accumulate_gptq_block_errors_into_pending_updates",
                AccumulateUpperTriangleOfColumnGram => "accumulate_upper_triangle_of_column_gram",
                FactorCholeskyDiagonalBlock => "factor_cholesky_diagonal_block",
                ScatterRows => "scatter_rows",
                SolveCholeskyPanel => "solve_cholesky_panel",
                SweepGptqColumnBlockToFp8E4m3 => "sweep_gptq_column_block_to_fp8_e4m3",
                SweepGptqColumnBlockToNvfp4 => "sweep_gptq_column_block_to_nvfp4",
                UpdateCholeskyTrailingRows => "update_cholesky_trailing_rows",
                RoundDoublesToFloats => "round_doubles_to_floats",
            ]
        )
    }

    #[must_use]
    pub const fn dynamic_shared_memory(self) -> KernelDynamicSharedMemory {
        if matches!(
            self,
            Self::AttendHeadsOverBf16KvCells
                | Self::AttendHeadsOverFp8E4m3KvCells
                | Self::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles
                | Self::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTiles
                | Self::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles
                | Self::LinearMmaRowGridTiles
                | Self::LogitMmaRowGridTiles
                | Self::Nvfp4LinearMmaRowGridTiles
                | Self::Nvfp4ExpertLinearMmaTiles
                | Self::Nvfp4ExpertLinearMmaTilesGatheringTokenRows
                | Self::Fp8E4m3LinearMmaRowGridTiles
                | Self::Fp8E4m3SplitOutputLinearMmaRowGridTiles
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
            Self::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsOfOneNewTokenPerSequence => {
                c"convolve_delta_net_inputs_and_derive_chunk_coefficients_of_one_new_token_per_sequence"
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
            Self::Fp8E4m3SplitOutputLinearMmaShortTiles => {
                c"fp8_e4m3_split_output_linear_mma_short_tiles"
            }
            Self::Fp8E4m3SplitOutputLinearMmaRowGridTiles => {
                c"fp8_e4m3_split_output_linear_mma_row_grid_tiles"
            }
            Self::Fp8E4m3SplitOutputLinearMmaTallTiles => {
                c"fp8_e4m3_split_output_linear_mma_tall_tiles"
            }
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
            Self::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles => {
                c"paired_fp8_e4m3_and_bf16_projections_mma_short_tiles"
            }
            Self::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTiles => {
                c"paired_fp8_e4m3_and_bf16_projections_mma_row_grid_tiles"
            }
            Self::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles => {
                c"paired_fp8_e4m3_and_bf16_projections_mma_tall_tiles"
            }
            Self::QuantizeFp8E4m3TokenRows => c"quantize_fp8_e4m3_token_rows",
            Self::QuantizeNvfp4TokenRows => c"quantize_nvfp4_token_rows",
            Self::RmsNormRows => c"rms_norm_rows",

            Self::RouteTokens => c"route_tokens",
            Self::SplitOutputLinearMmaShortTiles => c"split_output_linear_mma_short_tiles",
            Self::SplitOutputLinearMmaRowGridTiles => c"split_output_linear_mma_row_grid_tiles",
            Self::SplitOutputLinearMmaTallTiles => c"split_output_linear_mma_tall_tiles",
            Self::SigmoidGateElements => c"sigmoid_gate_elements",
            Self::SwigluAndQuantizeNvfp4GroupedRows => c"swiglu_and_quantize_nvfp4_grouped_rows",
            Self::SwigluAndQuantizeNvfp4Rows => c"swiglu_and_quantize_nvfp4_rows",
            Self::SwigluRows => c"swiglu_rows",
            Self::WriteBf16KvCells => c"write_bf16_kv_cells",
            Self::WriteFp8E4m3KvCells => c"write_fp8_e4m3_kv_cells",
            Self::AccumulateRunningAbsoluteMaximumOfRows => {
                c"accumulate_running_absolute_maximum_of_rows"
            }
            Self::AccumulateGptqBlockErrorsIntoPendingUpdates => {
                c"accumulate_gptq_block_errors_into_pending_updates"
            }
            Self::AccumulateUpperTriangleOfColumnGram => {
                c"accumulate_upper_triangle_of_column_gram"
            }
            Self::FactorCholeskyDiagonalBlock => c"factor_cholesky_diagonal_block",
            Self::ScatterRows => c"scatter_rows",
            Self::SolveCholeskyPanel => c"solve_cholesky_panel",
            Self::SweepGptqColumnBlockToFp8E4m3 => c"sweep_gptq_column_block_to_fp8_e4m3",
            Self::SweepGptqColumnBlockToNvfp4 => c"sweep_gptq_column_block_to_nvfp4",
            Self::UpdateCholeskyTrailingRows => c"update_cholesky_trailing_rows",
            Self::RoundDoublesToFloats => c"round_doubles_to_floats",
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
            Self::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsOfOneNewTokenPerSequence => 7,
            Self::DeriveRotaryCosinesAndSines => 8,
            Self::F32AffineRowTiles => 9,
            Self::F32AffineRows => 10,
            Self::F32LayerNormRows => 11,
            Self::F32WeightLogitRowTiles => 12,
            Self::F32WeightLogitRows => 13,
            Self::Fp8E4m3LinearMmaShortTiles => 14,
            Self::Fp8E4m3LinearMmaRowGridTiles => 15,
            Self::Fp8E4m3LinearMmaTallTiles => 16,
            Self::Fp8E4m3SplitOutputLinearMmaShortTiles => 17,
            Self::Fp8E4m3SplitOutputLinearMmaRowGridTiles => 18,
            Self::Fp8E4m3SplitOutputLinearMmaTallTiles => 19,
            Self::GatedDeltaRuleHeads => 20,
            Self::GatedDeltaRuleHeadsOfOneNewTokenPerSequence => 21,
            Self::GatedRmsNormRows => 22,
            Self::GatherEmbeddingRows => 23,
            Self::GatherF32EmbeddingRows => 24,
            Self::GroupExpertAssignments => 25,
            Self::HighestVocabularyLogitRows => 26,
            Self::LayerNormRows => 27,
            Self::LinearMmaShortTiles => 28,
            Self::LinearMmaRowGridTiles => 29,
            Self::LinearMmaTallTiles => 30,
            Self::LogitMmaShortTiles => 31,
            Self::LogitMmaRowGridTiles => 32,
            Self::LogitMmaTallTiles => 33,
            Self::LowRankUpdatedLinearRowTiles => 34,
            Self::LowRankUpdatedLinearRows => 35,
            Self::NormalizeAndRotateAttentionHeads => 36,
            Self::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients => 37,
            Self::Nvfp4ExpertLinearMmaTiles => 38,
            Self::Nvfp4ExpertLinearMmaTilesGatheringTokenRows => 39,
            Self::Nvfp4LinearMmaShortTiles => 40,
            Self::Nvfp4LinearMmaRowGridTiles => 41,
            Self::Nvfp4LinearMmaTallTiles => 42,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles => 43,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTiles => 44,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles => 45,
            Self::QuantizeFp8E4m3TokenRows => 46,
            Self::QuantizeNvfp4TokenRows => 47,
            Self::RmsNormRows => 48,
            Self::RouteTokens => 49,
            Self::SplitOutputLinearMmaShortTiles => 50,
            Self::SplitOutputLinearMmaRowGridTiles => 51,
            Self::SplitOutputLinearMmaTallTiles => 52,
            Self::SigmoidGateElements => 53,
            Self::SwigluAndQuantizeNvfp4GroupedRows => 54,
            Self::SwigluAndQuantizeNvfp4Rows => 55,
            Self::SwigluRows => 56,
            Self::WriteBf16KvCells => 57,
            Self::WriteFp8E4m3KvCells => 58,
            Self::AccumulateRunningAbsoluteMaximumOfRows => 59,
            Self::AccumulateGptqBlockErrorsIntoPendingUpdates => 60,
            Self::AccumulateUpperTriangleOfColumnGram => 61,
            Self::FactorCholeskyDiagonalBlock => 62,
            Self::ScatterRows => 63,
            Self::SolveCholeskyPanel => 64,
            Self::SweepGptqColumnBlockToFp8E4m3 => 65,
            Self::SweepGptqColumnBlockToNvfp4 => 66,
            Self::UpdateCholeskyTrailingRows => 67,
            Self::RoundDoublesToFloats => 68,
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
