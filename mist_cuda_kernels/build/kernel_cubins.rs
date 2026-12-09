use std::env;
use std::fs;
use std::path::PathBuf;

use mist_cuda_build::constants::VENDORED_CUTLASS_INCLUDE_DIRECTORY;
use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::macro_definition::MacroDefinition;
use mist_cuda_projection_tile_headers::constants::PROJECTION_TILE_HEADERS_DIRECTORY;
use mist_cuda_projection_tile_headers::constants::PROJECTION_TILE_MACRO_DEFINITIONS;

use crate::kernel_build_script_error::KernelBuildScriptError;

/// Output segments of a split-output projection: the four pieces of a fused input projection, a delta-net layer's q|k|v, z, beta and decay (commit `6b9d801`) or a gated attention layer's queries, gates, keys and values (TODO.md, "one split-output projection with four output segments").
const SPLIT_OUTPUT_SEGMENT_COUNT: u32 = 4;

const KERNEL_NAMES: [&str; 30] = [
    "f32_affine_row_tiles",
    "f32_affine_rows",
    "f32_weight_logit_row_tiles",
    "f32_weight_logit_rows",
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
    "logit_mma_short_tiles",
    "logit_mma_row_grid_tiles",
    "logit_mma_tall_tiles",
    "low_rank_updated_linear_row_tiles",
    "low_rank_updated_linear_rows",
    "nvfp4_linear_mma_short_tiles",
    "nvfp4_linear_mma_row_grid_tiles",
    "nvfp4_linear_mma_tall_tiles",
    "paired_fp8_e4m3_and_bf16_projections_mma_short_tiles",
    "paired_fp8_e4m3_and_bf16_projections_mma_row_grid_tiles_staged_by_tma",
    "paired_fp8_e4m3_and_bf16_projections_mma_tall_tiles",
    "split_output_linear_mma_short_tiles",
    "split_output_linear_mma_row_grid_tiles",
    "split_output_linear_mma_tall_tiles",
    "nvfp4_linear_mma_row_grid_tiles_staged_by_tma",
];

pub struct KernelCubins {
    out_dir: PathBuf,
}

impl KernelCubins {
    pub fn of_out_dir() -> Result<Self, KernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(KernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), KernelBuildScriptError> {
        let cuda_toolkit = CudaToolkit::Cuda13_2;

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
        .build(cuda_toolkit, &self.out_dir)
        .map_err(KernelBuildScriptError::KernelPackageNotBuilt)
        .and_then(|()| self.write_generated_rust_constants(cuda_toolkit))
    }

    fn write_generated_rust_constants(
        &self,
        cuda_toolkit: CudaToolkit,
    ) -> Result<(), KernelBuildScriptError> {
        fs::write(
            self.out_dir.join("kernels_cuda_toolkit_version.rs"),
            format!(
                "CudaVersion {{ major: {}, minor: {} }}",
                cuda_toolkit.major_version(),
                cuda_toolkit.minor_version()
            ),
        )
        .map_err(KernelBuildScriptError::KernelsCudaToolkitVersionNotWritten)
        .and_then(|()| {
            fs::write(
                self.out_dir.join("split_output_segment_count.rs"),
                format!("{SPLIT_OUTPUT_SEGMENT_COUNT}"),
            )
            .map_err(KernelBuildScriptError::SplitOutputSegmentCountNotWritten)
        })
    }
}
