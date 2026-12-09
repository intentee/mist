use std::env;
use std::fs;
use std::path::PathBuf;

use mist_cuda_build::constants::VENDORED_CUTLASS_INCLUDE_DIRECTORY;
use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::macro_definition::MacroDefinition;
use mist_cuda_projection_tile_headers::constants::PROJECTION_TILE_HEADERS_DIRECTORY;
use mist_cuda_projection_tile_headers::constants::PROJECTION_TILE_MACRO_DEFINITIONS;
use mist_cuda_projection_tile_shapes::constants::MMA_ACTIVATION_ROWS_PER_FRAGMENT;
use mist_cuda_projection_tile_shapes::constants::MMA_ROW_GRID_TILE_STAGING_WARPS;

use crate::kernel_build_script_error::KernelBuildScriptError;

/// MMA warps of one NVFP4 expert tile: 8 measured fastest at 64 concurrent requests against 2, 4 and 16 (TODO.md, "warps per block 2 / 4 / 8 / 16").
const NVFP4_EXPERT_TILE_MMA_WARPS: u32 = 8;
/// Row fragments of one NVFP4 expert tile, 32 rows: 35B prefill p50 291 ms against 313 and 301 ms for 1 and 2 fragments (TODO.md, "NVFP4 expert tiles hold up to 32 rows").
const NVFP4_EXPERT_TILE_ROW_FRAGMENTS: u32 = 4;
/// Chunk buffers of one NVFP4 expert tile: three leave one block per SM and measured slower (TODO.md, "Buffers: 2 (`NVFP4_EXPERT_TILE_CHUNK_BUFFERS`)").
const NVFP4_EXPERT_TILE_CHUNK_BUFFERS: u32 = 2;
/// Output segments of a split-output projection: the four pieces of a fused input projection, a delta-net layer's q|k|v, z, beta and decay (commit `6b9d801`) or a gated attention layer's queries, gates, keys and values (TODO.md, "one split-output projection with four output segments").
const SPLIT_OUTPUT_SEGMENT_COUNT: u32 = 4;
/// The most experts the routing and grouping kernels hold: one per thread of a `MAX_THREADS_PER_BLOCK` block and one per bit of a 32-lane warp's 32-bit slot words, as `kernels/mixture_of_experts.cuh` and `kernels/group_expert_assignments.cu` assert.
const MAX_EXPERT_COUNT: u32 = 1_024;
/// The most experts routed per token: one per lane of a 32-thread warp, as `kernels/mixture_of_experts.cuh` asserts.
const MAX_EXPERTS_PER_TOKEN: u32 = 32;

const KERNEL_NAMES: [&str; 36] = [
    "combine_expert_outputs",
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
    "group_expert_assignments",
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
    "nvfp4_expert_linear_mma_tiles",
    "nvfp4_expert_linear_mma_tiles_gathering_token_rows",
    "nvfp4_linear_mma_short_tiles",
    "nvfp4_linear_mma_row_grid_tiles",
    "nvfp4_linear_mma_tall_tiles",
    "paired_fp8_e4m3_and_bf16_projections_mma_short_tiles",
    "paired_fp8_e4m3_and_bf16_projections_mma_row_grid_tiles_staged_by_tma",
    "paired_fp8_e4m3_and_bf16_projections_mma_tall_tiles",
    "route_tokens",
    "split_output_linear_mma_short_tiles",
    "split_output_linear_mma_row_grid_tiles",
    "split_output_linear_mma_tall_tiles",
    "swiglu_and_quantize_nvfp4_grouped_rows",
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
                &[
                    MacroDefinition {
                        name: "MIST_MAX_EXPERT_COUNT",
                        value: MAX_EXPERT_COUNT,
                    },
                    MacroDefinition {
                        name: "MIST_MAX_EXPERTS_PER_TOKEN",
                        value: MAX_EXPERTS_PER_TOKEN,
                    },
                    MacroDefinition {
                        name: "MIST_NVFP4_EXPERT_TILE_CHUNK_BUFFERS",
                        value: NVFP4_EXPERT_TILE_CHUNK_BUFFERS,
                    },
                    MacroDefinition {
                        name: "MIST_NVFP4_EXPERT_TILE_MMA_WARPS",
                        value: NVFP4_EXPERT_TILE_MMA_WARPS,
                    },
                    MacroDefinition {
                        name: "MIST_NVFP4_EXPERT_TILE_ROW_FRAGMENTS",
                        value: NVFP4_EXPERT_TILE_ROW_FRAGMENTS,
                    },
                    MacroDefinition {
                        name: "MIST_SPLIT_OUTPUT_SEGMENT_COUNT",
                        value: SPLIT_OUTPUT_SEGMENT_COUNT,
                    },
                ],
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
                self.out_dir.join("nvfp4_expert_tile.rs"),
                format!(
                    "Nvfp4ExpertTile {{ mma_warps: {NVFP4_EXPERT_TILE_MMA_WARPS}, rows: {}, warps_with_staging: {} }}",
                    MMA_ACTIVATION_ROWS_PER_FRAGMENT.saturating_mul(NVFP4_EXPERT_TILE_ROW_FRAGMENTS),
                    NVFP4_EXPERT_TILE_MMA_WARPS.saturating_add(MMA_ROW_GRID_TILE_STAGING_WARPS)
                ),
            )
            .map_err(KernelBuildScriptError::Nvfp4ExpertTileNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("mixture_of_experts_limits.rs"),
                format!(
                    "MixtureOfExpertsLimits {{ max_expert_count: {MAX_EXPERT_COUNT}, max_experts_per_token: {MAX_EXPERTS_PER_TOKEN} }}"
                ),
            )
            .map_err(KernelBuildScriptError::MixtureOfExpertsLimitsNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("split_output_segment_count.rs"),
                format!("{SPLIT_OUTPUT_SEGMENT_COUNT}"),
            )
            .map_err(KernelBuildScriptError::SplitOutputSegmentCountNotWritten)
        })
    }
}
