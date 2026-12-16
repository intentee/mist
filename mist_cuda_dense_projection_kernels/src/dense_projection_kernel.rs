use std::ffi::CStr;

use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::dynamic_shared_memory_sizing::DynamicSharedMemorySizing;
use mist_cuda_cubin_kernel_launcher::embedded_kernel_cubin::EmbeddedKernelCubin;

include!(concat!(env!("OUT_DIR"), "/kernel_function_names.rs"));

macro_rules! kernel_cubins_and_function_names {
    ([$($variant:ident => $kernel_name:tt),* $(,)?]) => {
        impl DenseProjectionKernel {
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
    Fp8E4m3LinearMmaShortTiles => "fp8_e4m3_linear_mma_short_tiles",
    Fp8E4m3LinearMmaRowGridTilesStagedByTma => "fp8_e4m3_linear_mma_row_grid_tiles_staged_by_tma",
    Fp8E4m3LinearMmaTallTiles => "fp8_e4m3_linear_mma_tall_tiles",
    Fp8E4m3SplitOutputLinearMmaShortTiles => "fp8_e4m3_split_output_linear_mma_short_tiles",
    Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma => "fp8_e4m3_split_output_linear_mma_row_grid_tiles_staged_by_tma",
    Fp8E4m3SplitOutputLinearMmaTallTiles => "fp8_e4m3_split_output_linear_mma_tall_tiles",
    LinearMmaShortTiles => "linear_mma_short_tiles",
    LinearMmaRowGridTiles => "linear_mma_row_grid_tiles",
    LinearMmaTallTiles => "linear_mma_tall_tiles",
    LogitMmaShortTiles => "logit_mma_short_tiles",
    LogitMmaRowGridTiles => "logit_mma_row_grid_tiles",
    LogitMmaLargeRowGridTilesStagedByTma => "logit_mma_large_row_grid_tiles_staged_by_tma",
    LogitMmaTallTiles => "logit_mma_tall_tiles",
    Nvfp4LinearMmaShortTiles => "nvfp4_linear_mma_short_tiles",
    Nvfp4LinearMmaRowGridTiles => "nvfp4_linear_mma_row_grid_tiles",
    Nvfp4LinearMmaTallTiles => "nvfp4_linear_mma_tall_tiles",
    Nvfp4LogitMmaShortTiles => "nvfp4_logit_mma_short_tiles",
    Nvfp4LogitMmaRowGridTiles => "nvfp4_logit_mma_row_grid_tiles",
    Nvfp4LogitMmaRowGridTilesStagedByTma => "nvfp4_logit_mma_row_grid_tiles_staged_by_tma",
    Nvfp4LogitMmaTallTiles => "nvfp4_logit_mma_tall_tiles",
    PairedFp8E4m3AndBf16ProjectionsMmaShortTiles => "paired_fp8_e4m3_and_bf16_projections_mma_short_tiles",
    PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma => "paired_fp8_e4m3_and_bf16_projections_mma_row_grid_tiles_staged_by_tma",
    PairedFp8E4m3AndBf16ProjectionsMmaTallTiles => "paired_fp8_e4m3_and_bf16_projections_mma_tall_tiles",
    SplitOutputLinearMmaShortTiles => "split_output_linear_mma_short_tiles",
    SplitOutputLinearMmaRowGridTiles => "split_output_linear_mma_row_grid_tiles",
    LinearMmaLargeRowGridTilesStagedByTma => "linear_mma_large_row_grid_tiles_staged_by_tma",
    SplitOutputLinearMmaLargeRowGridTilesStagedByTma => "split_output_linear_mma_large_row_grid_tiles_staged_by_tma",
    SplitOutputLinearMmaTallTiles => "split_output_linear_mma_tall_tiles",
    Nvfp4LinearMmaRowGridTilesStagedByTma => "nvfp4_linear_mma_row_grid_tiles_staged_by_tma",
    LinearScaleSiluMmaShortTiles => "linear_scale_silu_mma_short_tiles",
    LinearScaleSiluMmaRowGridTiles => "linear_scale_silu_mma_row_grid_tiles",
    LinearMmaSplitKPartialTiles => "linear_mma_split_k_partial_tiles",
    LinearMmaSplitKRowGridPartialTiles => "linear_mma_split_k_row_grid_partial_tiles",
    LinearScaleSiluMmaTallTiles => "linear_scale_silu_mma_tall_tiles",
    ReduceScaleSiluSplitKRows => "reduce_scale_silu_split_k_rows",
    LinearStreamMixMmaTiles => "linear_stream_mix_mma_tiles",
    RouterAndSplitOutputLinearMmaShortTiles => "router_and_split_output_linear_mma_short_tiles",
    RouterAndSplitOutputLinearMmaRowGridTiles => "router_and_split_output_linear_mma_row_grid_tiles",
    RouterAndSplitOutputLinearMmaTallTiles => "router_and_split_output_linear_mma_tall_tiles",
]);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DenseProjectionKernel {
    Fp8E4m3LinearMmaShortTiles,
    Fp8E4m3LinearMmaRowGridTilesStagedByTma,
    Fp8E4m3LinearMmaTallTiles,
    Fp8E4m3SplitOutputLinearMmaShortTiles,
    Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma,
    Fp8E4m3SplitOutputLinearMmaTallTiles,
    LinearMmaShortTiles,
    LinearMmaRowGridTiles,
    LinearMmaTallTiles,
    LogitMmaShortTiles,
    LogitMmaRowGridTiles,
    LogitMmaLargeRowGridTilesStagedByTma,
    LogitMmaTallTiles,
    Nvfp4LinearMmaShortTiles,
    Nvfp4LinearMmaRowGridTiles,
    Nvfp4LinearMmaTallTiles,
    Nvfp4LogitMmaShortTiles,
    Nvfp4LogitMmaRowGridTiles,
    Nvfp4LogitMmaRowGridTilesStagedByTma,
    Nvfp4LogitMmaTallTiles,
    PairedFp8E4m3AndBf16ProjectionsMmaShortTiles,
    PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma,
    PairedFp8E4m3AndBf16ProjectionsMmaTallTiles,
    SplitOutputLinearMmaShortTiles,
    SplitOutputLinearMmaRowGridTiles,
    LinearMmaLargeRowGridTilesStagedByTma,
    SplitOutputLinearMmaLargeRowGridTilesStagedByTma,
    SplitOutputLinearMmaTallTiles,
    Nvfp4LinearMmaRowGridTilesStagedByTma,
    LinearScaleSiluMmaShortTiles,
    LinearScaleSiluMmaRowGridTiles,
    LinearMmaSplitKPartialTiles,
    LinearMmaSplitKRowGridPartialTiles,
    LinearScaleSiluMmaTallTiles,
    ReduceScaleSiluSplitKRows,
    LinearStreamMixMmaTiles,
    RouterAndSplitOutputLinearMmaShortTiles,
    RouterAndSplitOutputLinearMmaRowGridTiles,
    RouterAndSplitOutputLinearMmaTallTiles,
}

impl DenseProjectionKernel {
    const fn dynamic_shared_memory(self) -> DynamicSharedMemorySizing {
        if matches!(
            self,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles
                | Self::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma
                | Self::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles
                | Self::LinearMmaRowGridTiles
                | Self::LogitMmaRowGridTiles
                | Self::LogitMmaLargeRowGridTilesStagedByTma
                | Self::Nvfp4LinearMmaRowGridTiles
                | Self::Nvfp4LinearMmaRowGridTilesStagedByTma
                | Self::Nvfp4LogitMmaRowGridTiles
                | Self::Nvfp4LogitMmaRowGridTilesStagedByTma
                | Self::Fp8E4m3LinearMmaRowGridTilesStagedByTma
                | Self::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma
                | Self::SplitOutputLinearMmaRowGridTiles
                | Self::LinearMmaLargeRowGridTilesStagedByTma
                | Self::SplitOutputLinearMmaLargeRowGridTilesStagedByTma
                | Self::LinearScaleSiluMmaRowGridTiles
                | Self::LinearMmaSplitKRowGridPartialTiles
                | Self::RouterAndSplitOutputLinearMmaRowGridTiles
        ) {
            DynamicSharedMemorySizing::ReadFromModuleSymbol
        } else {
            DynamicSharedMemorySizing::Unused
        }
    }
}

impl CudaKernelFamily for DenseProjectionKernel {
    fn all() -> &'static [Self] {
        &[
            Self::Fp8E4m3LinearMmaShortTiles,
            Self::Fp8E4m3LinearMmaRowGridTilesStagedByTma,
            Self::Fp8E4m3LinearMmaTallTiles,
            Self::Fp8E4m3SplitOutputLinearMmaShortTiles,
            Self::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma,
            Self::Fp8E4m3SplitOutputLinearMmaTallTiles,
            Self::LinearMmaShortTiles,
            Self::LinearMmaRowGridTiles,
            Self::LinearMmaTallTiles,
            Self::LogitMmaShortTiles,
            Self::LogitMmaRowGridTiles,
            Self::LogitMmaTallTiles,
            Self::Nvfp4LinearMmaShortTiles,
            Self::Nvfp4LinearMmaRowGridTiles,
            Self::Nvfp4LinearMmaTallTiles,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles,
            Self::SplitOutputLinearMmaShortTiles,
            Self::SplitOutputLinearMmaRowGridTiles,
            Self::SplitOutputLinearMmaTallTiles,
            Self::Nvfp4LinearMmaRowGridTilesStagedByTma,
            Self::LinearMmaLargeRowGridTilesStagedByTma,
            Self::SplitOutputLinearMmaLargeRowGridTilesStagedByTma,
            Self::LinearScaleSiluMmaShortTiles,
            Self::LinearScaleSiluMmaRowGridTiles,
            Self::LinearScaleSiluMmaTallTiles,
            Self::LinearStreamMixMmaTiles,
            Self::RouterAndSplitOutputLinearMmaShortTiles,
            Self::RouterAndSplitOutputLinearMmaRowGridTiles,
            Self::RouterAndSplitOutputLinearMmaTallTiles,
            Self::LinearMmaSplitKPartialTiles,
            Self::ReduceScaleSiluSplitKRows,
            Self::LogitMmaLargeRowGridTilesStagedByTma,
            Self::Nvfp4LogitMmaShortTiles,
            Self::Nvfp4LogitMmaRowGridTiles,
            Self::Nvfp4LogitMmaRowGridTilesStagedByTma,
            Self::Nvfp4LogitMmaTallTiles,
            Self::LinearMmaSplitKRowGridPartialTiles,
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
            Self::Fp8E4m3LinearMmaShortTiles => 0,
            Self::Fp8E4m3LinearMmaRowGridTilesStagedByTma => 1,
            Self::Fp8E4m3LinearMmaTallTiles => 2,
            Self::Fp8E4m3SplitOutputLinearMmaShortTiles => 3,
            Self::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma => 4,
            Self::Fp8E4m3SplitOutputLinearMmaTallTiles => 5,
            Self::LinearMmaShortTiles => 6,
            Self::LinearMmaRowGridTiles => 7,
            Self::LinearMmaTallTiles => 8,
            Self::LogitMmaShortTiles => 9,
            Self::LogitMmaRowGridTiles => 10,
            Self::LogitMmaTallTiles => 11,
            Self::Nvfp4LinearMmaShortTiles => 12,
            Self::Nvfp4LinearMmaRowGridTiles => 13,
            Self::Nvfp4LinearMmaTallTiles => 14,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles => 15,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma => 16,
            Self::PairedFp8E4m3AndBf16ProjectionsMmaTallTiles => 17,
            Self::SplitOutputLinearMmaShortTiles => 18,
            Self::SplitOutputLinearMmaRowGridTiles => 19,
            Self::SplitOutputLinearMmaTallTiles => 20,
            Self::Nvfp4LinearMmaRowGridTilesStagedByTma => 21,
            Self::LinearMmaLargeRowGridTilesStagedByTma => 22,
            Self::SplitOutputLinearMmaLargeRowGridTilesStagedByTma => 23,
            Self::LinearScaleSiluMmaShortTiles => 24,
            Self::LinearScaleSiluMmaRowGridTiles => 25,
            Self::LinearScaleSiluMmaTallTiles => 26,
            Self::LinearStreamMixMmaTiles => 27,
            Self::RouterAndSplitOutputLinearMmaShortTiles => 28,
            Self::RouterAndSplitOutputLinearMmaRowGridTiles => 29,
            Self::RouterAndSplitOutputLinearMmaTallTiles => 30,
            Self::LinearMmaSplitKPartialTiles => 31,
            Self::ReduceScaleSiluSplitKRows => 32,
            Self::LogitMmaLargeRowGridTilesStagedByTma => 33,
            Self::Nvfp4LogitMmaShortTiles => 34,
            Self::Nvfp4LogitMmaRowGridTiles => 35,
            Self::Nvfp4LogitMmaRowGridTilesStagedByTma => 36,
            Self::Nvfp4LogitMmaTallTiles => 37,
            Self::LinearMmaSplitKRowGridPartialTiles => 38,
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_cuda_cubin_kernel_launcher::cuda_kernel_family::CudaKernelFamily;

    use super::DenseProjectionKernel;

    #[test]
    fn every_kernel_sits_at_its_ordinal_in_the_kernel_list() {
        assert!(
            DenseProjectionKernel::all()
                .iter()
                .enumerate()
                .all(|(index, kernel)| kernel.ordinal() == index)
        );
    }
}
