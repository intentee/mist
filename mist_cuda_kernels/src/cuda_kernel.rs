use std::ffi::CStr;

use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! kernel_cubins_and_function_names {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl CudaKernel {
            const fn cubin(self) -> &'static [u8] {
                match self {
                    $(Self::$variant => {
                        include_bytes!(concat!(env!("OUT_DIR"), "/", $kernel_name, ".cubin"))
                    })*
                }
            }

            const fn function_name(self) -> &'static CStr {
                match self {
                    $(Self::$variant => kernel_function_name!($kernel_name),)*
                }
            }
        }
    };
}

kernel_cubins_and_function_names!([
    AttendHeadsOverBf16KvCells => "attend_heads_over_bf16_kv_cells",
    AttendHeadsOverFp8E4m3KvCells => "attend_heads_over_fp8_e4m3_kv_cells",
    CombineExpertOutputs => "combine_expert_outputs",
    ConvolveChannelsAndDeriveTokenGates => "convolve_channels_and_derive_token_gates",
    DeriveDeltaRuleInputsOfOneNewTokenPerSequence => "derive_delta_rule_inputs_of_one_new_token_per_sequence",
    DeriveRotaryCosinesAndSines => "derive_rotary_cosines_and_sines",
    F32AffineRowTiles => "f32_affine_row_tiles",
    F32AffineRows => "f32_affine_rows",
    F32WeightLogitRowTiles => "f32_weight_logit_row_tiles",
    F32WeightLogitRows => "f32_weight_logit_rows",
    Fp8E4m3LinearMmaShortTiles => "fp8_e4m3_linear_mma_short_tiles",
    Fp8E4m3LinearMmaRowGridTilesStagedByTma => "fp8_e4m3_linear_mma_row_grid_tiles_staged_by_tma",
    Fp8E4m3LinearMmaTallTiles => "fp8_e4m3_linear_mma_tall_tiles",
    Fp8E4m3SplitOutputLinearMmaShortTiles => "fp8_e4m3_split_output_linear_mma_short_tiles",
    Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma => "fp8_e4m3_split_output_linear_mma_row_grid_tiles_staged_by_tma",
    Fp8E4m3SplitOutputLinearMmaTallTiles => "fp8_e4m3_split_output_linear_mma_tall_tiles",
    GatedDeltaRuleHeads => "gated_delta_rule_heads",
    GatedDeltaRuleHeadsOfOneNewTokenPerSequence => "gated_delta_rule_heads_of_one_new_token_per_sequence",
    GroupExpertAssignments => "group_expert_assignments",
    HighestVocabularyLogitRows => "highest_vocabulary_logit_rows",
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
    PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma => "paired_fp8_e4m3_and_bf16_projections_mma_row_grid_tiles_staged_by_tma",
    PairedFp8E4m3AndBf16ProjectionsMmaTallTiles => "paired_fp8_e4m3_and_bf16_projections_mma_tall_tiles",
    RouteTokens => "route_tokens",
    SplitOutputLinearMmaShortTiles => "split_output_linear_mma_short_tiles",
    SplitOutputLinearMmaRowGridTiles => "split_output_linear_mma_row_grid_tiles",
    LinearMmaLargeRowGridTilesStagedByTma => "linear_mma_large_row_grid_tiles_staged_by_tma",
    SplitOutputLinearMmaLargeRowGridTilesStagedByTma => "split_output_linear_mma_large_row_grid_tiles_staged_by_tma",
    SplitOutputLinearMmaTallTiles => "split_output_linear_mma_tall_tiles",
    SigmoidGateElements => "sigmoid_gate_elements",
    SwigluAndQuantizeNvfp4GroupedRows => "swiglu_and_quantize_nvfp4_grouped_rows",
    SwigluAndQuantizeNvfp4Rows => "swiglu_and_quantize_nvfp4_rows",
    SwigluRows => "swiglu_rows",
    WriteBf16KvCells => "write_bf16_kv_cells",
    WriteFp8E4m3KvCells => "write_fp8_e4m3_kv_cells",
    AccumulateRunningAbsoluteMaximumOfRows => "accumulate_running_absolute_maximum_of_rows",
    AccumulateUpperTriangleOfColumnGram => "accumulate_upper_triangle_of_column_gram",
    ScatterRows => "scatter_rows",
    AttendHeadsOverBf16KvCellsInRowBlockPairs => "attend_heads_over_bf16_kv_cells_in_row_block_pairs",
    Nvfp4LinearMmaRowGridTilesStagedByTma => "nvfp4_linear_mma_row_grid_tiles_staged_by_tma",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaKernel {
    AttendHeadsOverBf16KvCells,
    AttendHeadsOverFp8E4m3KvCells,
    CombineExpertOutputs,
    ConvolveChannelsAndDeriveTokenGates,
    DeriveDeltaRuleInputsOfOneNewTokenPerSequence,
    DeriveRotaryCosinesAndSines,
    F32AffineRowTiles,
    F32AffineRows,
    F32WeightLogitRowTiles,
    F32WeightLogitRows,
    Fp8E4m3LinearMmaShortTiles,
    Fp8E4m3LinearMmaRowGridTilesStagedByTma,
    Fp8E4m3LinearMmaTallTiles,
    Fp8E4m3SplitOutputLinearMmaShortTiles,
    Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma,
    Fp8E4m3SplitOutputLinearMmaTallTiles,
    GatedDeltaRuleHeads,
    GatedDeltaRuleHeadsOfOneNewTokenPerSequence,
    GroupExpertAssignments,
    HighestVocabularyLogitRows,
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
    PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma,
    PairedFp8E4m3AndBf16ProjectionsMmaTallTiles,
    RouteTokens,
    SplitOutputLinearMmaShortTiles,
    SplitOutputLinearMmaRowGridTiles,
    LinearMmaLargeRowGridTilesStagedByTma,
    SplitOutputLinearMmaLargeRowGridTilesStagedByTma,
    SplitOutputLinearMmaTallTiles,
    SigmoidGateElements,
    SwigluAndQuantizeNvfp4GroupedRows,
    SwigluAndQuantizeNvfp4Rows,
    SwigluRows,
    WriteBf16KvCells,
    WriteFp8E4m3KvCells,
    AccumulateRunningAbsoluteMaximumOfRows,
    AccumulateUpperTriangleOfColumnGram,
    ScatterRows,
    AttendHeadsOverBf16KvCellsInRowBlockPairs,
    Nvfp4LinearMmaRowGridTilesStagedByTma,
}

impl CudaKernel {
    const fn dynamic_shared_memory(self) -> DynamicSharedMemorySizing {
        if matches!(
            self,
            Self::AttendHeadsOverBf16KvCells
                | Self::AttendHeadsOverBf16KvCellsInRowBlockPairs
                | Self::AttendHeadsOverFp8E4m3KvCells
                | Self::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles
                | Self::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma
                | Self::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles
                | Self::LinearMmaRowGridTiles
                | Self::LogitMmaRowGridTiles
                | Self::Nvfp4LinearMmaRowGridTiles
                | Self::Nvfp4LinearMmaRowGridTilesStagedByTma
                | Self::Nvfp4ExpertLinearMmaTiles
                | Self::Nvfp4ExpertLinearMmaTilesGatheringTokenRows
                | Self::Fp8E4m3LinearMmaRowGridTilesStagedByTma
                | Self::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma
                | Self::SplitOutputLinearMmaRowGridTiles
                | Self::LinearMmaLargeRowGridTilesStagedByTma
                | Self::SplitOutputLinearMmaLargeRowGridTilesStagedByTma
        ) {
            DynamicSharedMemorySizing::ReadFromModuleSymbol
        } else {
            DynamicSharedMemorySizing::Unused
        }
    }
}

impl CudaKernelFamily for CudaKernel {
    fn all() -> &'static [Self] {
        &[
            Self::AttendHeadsOverBf16KvCells,
            Self::AttendHeadsOverFp8E4m3KvCells,
            Self::CombineExpertOutputs,
            Self::ConvolveChannelsAndDeriveTokenGates,
            Self::DeriveDeltaRuleInputsOfOneNewTokenPerSequence,
            Self::DeriveRotaryCosinesAndSines,
            Self::F32AffineRowTiles,
            Self::F32AffineRows,
            Self::F32WeightLogitRowTiles,
            Self::F32WeightLogitRows,
            Self::Fp8E4m3LinearMmaShortTiles,
            Self::Fp8E4m3LinearMmaRowGridTilesStagedByTma,
            Self::Fp8E4m3LinearMmaTallTiles,
            Self::Fp8E4m3SplitOutputLinearMmaShortTiles,
            Self::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma,
            Self::Fp8E4m3SplitOutputLinearMmaTallTiles,
            Self::GatedDeltaRuleHeads,
            Self::GatedDeltaRuleHeadsOfOneNewTokenPerSequence,
            Self::GroupExpertAssignments,
            Self::HighestVocabularyLogitRows,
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
            Self::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles,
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
            Self::AccumulateUpperTriangleOfColumnGram,
            Self::ScatterRows,
            Self::AttendHeadsOverBf16KvCellsInRowBlockPairs,
            Self::Nvfp4LinearMmaRowGridTilesStagedByTma,
            Self::LinearMmaLargeRowGridTilesStagedByTma,
            Self::SplitOutputLinearMmaLargeRowGridTilesStagedByTma,
        ]
    }

    fn image(self) -> EmbeddedKernelCubin {
        EmbeddedKernelCubin {
            cubin: self.cubin(),
            function_name: self.function_name(),
            dynamic_shared_memory: self.dynamic_shared_memory(),
        }
    }

    fn ordinal(self) -> usize {
        match self {
            Self::AttendHeadsOverBf16KvCells => 0,
            Self::AttendHeadsOverFp8E4m3KvCells => 1,
            Self::CombineExpertOutputs => 2,
            Self::ConvolveChannelsAndDeriveTokenGates => 3,
            Self::DeriveDeltaRuleInputsOfOneNewTokenPerSequence => 4,
            Self::DeriveRotaryCosinesAndSines => 5,
            Self::F32AffineRowTiles => 6,
            Self::F32AffineRows => 7,
            Self::F32WeightLogitRowTiles => 8,
            Self::F32WeightLogitRows => 9,
            Self::Fp8E4m3LinearMmaShortTiles => 10,
            Self::Fp8E4m3LinearMmaRowGridTilesStagedByTma => 11,
            Self::Fp8E4m3LinearMmaTallTiles => 12,
            Self::Fp8E4m3SplitOutputLinearMmaShortTiles => 13,
            Self::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma => 14,
            Self::Fp8E4m3SplitOutputLinearMmaTallTiles => 15,
            Self::GatedDeltaRuleHeads => 16,
            Self::GatedDeltaRuleHeadsOfOneNewTokenPerSequence => 17,
            Self::GroupExpertAssignments => 18,
            Self::HighestVocabularyLogitRows => 19,
            Self::LinearMmaShortTiles => 20,
            Self::LinearMmaRowGridTiles => 21,
            Self::LinearMmaTallTiles => 22,
            Self::LogitMmaShortTiles => 23,
            Self::LogitMmaRowGridTiles => 24,
            Self::LogitMmaTallTiles => 25,
            Self::LowRankUpdatedLinearRowTiles => 26,
            Self::LowRankUpdatedLinearRows => 27,
            Self::NormalizeAndRotateAttentionHeads => 28,
            Self::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients => 29,
            Self::Nvfp4ExpertLinearMmaTiles => 30,
            Self::Nvfp4ExpertLinearMmaTilesGatheringTokenRows => 31,
            Self::Nvfp4LinearMmaShortTiles => 32,
            Self::Nvfp4LinearMmaRowGridTiles => 33,
            Self::Nvfp4LinearMmaTallTiles => 34,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles => 35,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma => 36,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles => 37,
            Self::RouteTokens => 38,
            Self::SplitOutputLinearMmaShortTiles => 39,
            Self::SplitOutputLinearMmaRowGridTiles => 40,
            Self::SplitOutputLinearMmaTallTiles => 41,
            Self::SigmoidGateElements => 42,
            Self::SwigluAndQuantizeNvfp4GroupedRows => 43,
            Self::SwigluAndQuantizeNvfp4Rows => 44,
            Self::SwigluRows => 45,
            Self::WriteBf16KvCells => 46,
            Self::WriteFp8E4m3KvCells => 47,
            Self::AccumulateRunningAbsoluteMaximumOfRows => 48,
            Self::AccumulateUpperTriangleOfColumnGram => 49,
            Self::ScatterRows => 50,
            Self::AttendHeadsOverBf16KvCellsInRowBlockPairs => 51,
            Self::Nvfp4LinearMmaRowGridTilesStagedByTma => 52,
            Self::LinearMmaLargeRowGridTilesStagedByTma => 53,
            Self::SplitOutputLinearMmaLargeRowGridTilesStagedByTma => 54,
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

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
