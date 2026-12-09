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
    CombineExpertOutputs => "combine_expert_outputs",
    ConvolveChannelsAndDeriveTokenGates => "convolve_channels_and_derive_token_gates",
    DeriveDeltaRuleInputsOfOneNewTokenPerSequence => "derive_delta_rule_inputs_of_one_new_token_per_sequence",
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
    LinearMmaShortTiles => "linear_mma_short_tiles",
    LinearMmaRowGridTiles => "linear_mma_row_grid_tiles",
    LinearMmaTallTiles => "linear_mma_tall_tiles",
    LogitMmaShortTiles => "logit_mma_short_tiles",
    LogitMmaRowGridTiles => "logit_mma_row_grid_tiles",
    LogitMmaTallTiles => "logit_mma_tall_tiles",
    LowRankUpdatedLinearRowTiles => "low_rank_updated_linear_row_tiles",
    LowRankUpdatedLinearRows => "low_rank_updated_linear_rows",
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
    SwigluAndQuantizeNvfp4GroupedRows => "swiglu_and_quantize_nvfp4_grouped_rows",
    Nvfp4LinearMmaRowGridTilesStagedByTma => "nvfp4_linear_mma_row_grid_tiles_staged_by_tma",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaKernel {
    CombineExpertOutputs,
    ConvolveChannelsAndDeriveTokenGates,
    DeriveDeltaRuleInputsOfOneNewTokenPerSequence,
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
    LinearMmaShortTiles,
    LinearMmaRowGridTiles,
    LinearMmaTallTiles,
    LogitMmaShortTiles,
    LogitMmaRowGridTiles,
    LogitMmaTallTiles,
    LowRankUpdatedLinearRowTiles,
    LowRankUpdatedLinearRows,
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
    SwigluAndQuantizeNvfp4GroupedRows,
    Nvfp4LinearMmaRowGridTilesStagedByTma,
}

impl CudaKernel {
    const fn dynamic_shared_memory(self) -> DynamicSharedMemorySizing {
        if matches!(
            self,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles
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
            Self::CombineExpertOutputs,
            Self::ConvolveChannelsAndDeriveTokenGates,
            Self::DeriveDeltaRuleInputsOfOneNewTokenPerSequence,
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
            Self::LinearMmaShortTiles,
            Self::LinearMmaRowGridTiles,
            Self::LinearMmaTallTiles,
            Self::LogitMmaShortTiles,
            Self::LogitMmaRowGridTiles,
            Self::LogitMmaTallTiles,
            Self::LowRankUpdatedLinearRowTiles,
            Self::LowRankUpdatedLinearRows,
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
            Self::SwigluAndQuantizeNvfp4GroupedRows,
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
            Self::CombineExpertOutputs => 0,
            Self::ConvolveChannelsAndDeriveTokenGates => 1,
            Self::DeriveDeltaRuleInputsOfOneNewTokenPerSequence => 2,
            Self::F32AffineRowTiles => 3,
            Self::F32AffineRows => 4,
            Self::F32WeightLogitRowTiles => 5,
            Self::F32WeightLogitRows => 6,
            Self::Fp8E4m3LinearMmaShortTiles => 7,
            Self::Fp8E4m3LinearMmaRowGridTilesStagedByTma => 8,
            Self::Fp8E4m3LinearMmaTallTiles => 9,
            Self::Fp8E4m3SplitOutputLinearMmaShortTiles => 10,
            Self::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma => 11,
            Self::Fp8E4m3SplitOutputLinearMmaTallTiles => 12,
            Self::GatedDeltaRuleHeads => 13,
            Self::GatedDeltaRuleHeadsOfOneNewTokenPerSequence => 14,
            Self::GroupExpertAssignments => 15,
            Self::LinearMmaShortTiles => 16,
            Self::LinearMmaRowGridTiles => 17,
            Self::LinearMmaTallTiles => 18,
            Self::LogitMmaShortTiles => 19,
            Self::LogitMmaRowGridTiles => 20,
            Self::LogitMmaTallTiles => 21,
            Self::LowRankUpdatedLinearRowTiles => 22,
            Self::LowRankUpdatedLinearRows => 23,
            Self::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients => 24,
            Self::Nvfp4ExpertLinearMmaTiles => 25,
            Self::Nvfp4ExpertLinearMmaTilesGatheringTokenRows => 26,
            Self::Nvfp4LinearMmaShortTiles => 27,
            Self::Nvfp4LinearMmaRowGridTiles => 28,
            Self::Nvfp4LinearMmaTallTiles => 29,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles => 30,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma => 31,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles => 32,
            Self::RouteTokens => 33,
            Self::SplitOutputLinearMmaShortTiles => 34,
            Self::SplitOutputLinearMmaRowGridTiles => 35,
            Self::SplitOutputLinearMmaTallTiles => 36,
            Self::SwigluAndQuantizeNvfp4GroupedRows => 37,
            Self::Nvfp4LinearMmaRowGridTilesStagedByTma => 38,
            Self::LinearMmaLargeRowGridTilesStagedByTma => 39,
            Self::SplitOutputLinearMmaLargeRowGridTilesStagedByTma => 40,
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
