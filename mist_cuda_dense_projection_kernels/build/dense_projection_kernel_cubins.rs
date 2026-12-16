use std::env;
use std::fs;
use std::path::PathBuf;

use mist_cuda_build::constants::VENDORED_CUTLASS_INCLUDE_DIRECTORY;
use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::macro_definition::MacroDefinition;
use mist_cuda_projection_tile_headers::constants::PROJECTION_TILE_HEADERS_DIRECTORY;
use mist_cuda_projection_tile_headers::constants::PROJECTION_TILE_MACRO_DEFINITIONS;

use crate::dense_projection_kernel_build_script_error::DenseProjectionKernelBuildScriptError;

/// Output segments of a split-output projection: the four pieces of a fused input projection, a delta-net layer's q|k|v, z, beta and decay or a gated attention layer's queries, gates, keys and values.
const SPLIT_OUTPUT_SEGMENT_COUNT: u32 = 4;

const KERNEL_NAMES: [&str; 39] = [
    "fp8_e4m3_linear_mma_short_tiles",
    "fp8_e4m3_linear_mma_row_grid_tiles_staged_by_tma",
    "fp8_e4m3_linear_mma_tall_tiles",
    "fp8_e4m3_split_output_linear_mma_short_tiles",
    "fp8_e4m3_split_output_linear_mma_row_grid_tiles_staged_by_tma",
    "fp8_e4m3_split_output_linear_mma_tall_tiles",
    "linear_mma_short_tiles",
    "linear_mma_row_grid_tiles",
    "linear_mma_large_row_grid_tiles_staged_by_tma",
    "split_output_linear_mma_large_row_grid_tiles_staged_by_tma",
    "linear_mma_tall_tiles",
    "linear_scale_silu_mma_short_tiles",
    "linear_scale_silu_mma_row_grid_tiles",
    "linear_mma_split_k_partial_tiles",
    "linear_mma_split_k_row_grid_partial_tiles",
    "linear_scale_silu_mma_tall_tiles",
    "reduce_scale_silu_split_k_rows",
    "linear_stream_mix_mma_tiles",
    "logit_mma_short_tiles",
    "logit_mma_row_grid_tiles",
    "logit_mma_large_row_grid_tiles_staged_by_tma",
    "logit_mma_tall_tiles",
    "nvfp4_linear_mma_short_tiles",
    "nvfp4_linear_mma_row_grid_tiles",
    "nvfp4_linear_mma_tall_tiles",
    "nvfp4_logit_mma_short_tiles",
    "nvfp4_logit_mma_row_grid_tiles",
    "nvfp4_logit_mma_row_grid_tiles_staged_by_tma",
    "nvfp4_logit_mma_tall_tiles",
    "paired_fp8_e4m3_and_bf16_projections_mma_short_tiles",
    "paired_fp8_e4m3_and_bf16_projections_mma_row_grid_tiles_staged_by_tma",
    "paired_fp8_e4m3_and_bf16_projections_mma_tall_tiles",
    "router_and_split_output_linear_mma_short_tiles",
    "router_and_split_output_linear_mma_row_grid_tiles",
    "router_and_split_output_linear_mma_tall_tiles",
    "split_output_linear_mma_short_tiles",
    "split_output_linear_mma_row_grid_tiles",
    "split_output_linear_mma_tall_tiles",
    "nvfp4_linear_mma_row_grid_tiles_staged_by_tma",
];

pub struct DenseProjectionKernelCubins {
    out_dir: PathBuf,
}

impl DenseProjectionKernelCubins {
    pub fn of_out_dir() -> Result<Self, DenseProjectionKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(DenseProjectionKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), DenseProjectionKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            include_directories: vec![PathBuf::from(PROJECTION_TILE_HEADERS_DIRECTORY)],
            system_include_directories: vec![PathBuf::from(VENDORED_CUTLASS_INCLUDE_DIRECTORY)],
            macro_definitions: [
                PROJECTION_TILE_MACRO_DEFINITIONS.as_slice(),
                &[MacroDefinition {
                    name: "MIST_SPLIT_OUTPUT_SEGMENT_COUNT",
                    value: SPLIT_OUTPUT_SEGMENT_COUNT,
                }],
            ]
            .concat(),
        }
        .build(&self.out_dir)
        .map_err(DenseProjectionKernelBuildScriptError::KernelPackageNotBuilt)
        .and_then(|()| self.write_generated_rust_constants())
    }

    fn write_generated_rust_constants(&self) -> Result<(), DenseProjectionKernelBuildScriptError> {
        fs::write(
            self.out_dir.join("split_output_segment_count.rs"),
            format!("{SPLIT_OUTPUT_SEGMENT_COUNT}"),
        )
        .map_err(DenseProjectionKernelBuildScriptError::SplitOutputSegmentCountNotWritten)
    }
}
