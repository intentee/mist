use std::env;
use std::fs;
use std::path::PathBuf;

use mist_cuda_build::constants::VENDORED_CUTLASS_INCLUDE_DIRECTORY;
use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::macro_definition::MacroDefinition;
use mist_cuda_projection_tile_headers::constants::PROJECTION_TILE_HEADERS_DIRECTORY;
use mist_cuda_projection_tile_headers::constants::PROJECTION_TILE_MACRO_DEFINITIONS;
use mist_cuda_projection_tile_shapes::constants::MMA_ACTIVATION_ROWS_PER_FRAGMENT;
use mist_cuda_projection_tile_shapes::constants::MMA_ROW_GRID_TILE_STAGING_WARPS;

use crate::routed_experts_kernel_build_script_error::RoutedExpertsKernelBuildScriptError;

/// MMA warps of one NVFP4 expert tile: 8 measured fastest at 64 concurrent requests against 2, 4 and 16.
const NVFP4_EXPERT_TILE_MMA_WARPS: u32 = 8;
/// Row fragments of one NVFP4 expert tile, 32 rows: 35B prefill p50 291 ms against 313 and 301 ms for 1 and 2 fragments.
const NVFP4_EXPERT_TILE_ROW_FRAGMENTS: u32 = 4;
/// Chunk buffers of one NVFP4 expert tile: three leave one block per SM and measured slower.
const NVFP4_EXPERT_TILE_CHUNK_BUFFERS: u32 = 2;
/// The most experts the routing and grouping kernels hold: one per thread of a `MAX_THREADS_PER_BLOCK` block and one per bit of a 32-lane warp's 32-bit slot words, as `kernels/mixture_of_experts.cuh` and `kernels/group_expert_assignments.cu` assert.
const MAX_EXPERT_COUNT: u32 = 1_024;
/// The most experts routed per token: one per lane of a 32-thread warp, as `kernels/mixture_of_experts.cuh` asserts.
const MAX_EXPERTS_PER_TOKEN: u32 = 32;
const KERNEL_NAMES: [&str; 12] = [
    "combine_expert_outputs",
    "group_expert_assignments",
    "group_expert_assignments_count_blocks",
    "group_expert_assignments_scan_blocks",
    "group_expert_assignments_scatter_blocks",
    "nvfp4_expert_gate_up_swiglu_quantize_small_m",
    "nvfp4_expert_linear_mma_tiles",
    "nvfp4_expert_linear_mma_tiles_gathering_token_rows",
    "nvfp4_expert_linear_mma_tiles_gathering_token_rows_staged_by_tma",
    "nvfp4_expert_linear_mma_tiles_staged_by_tma",
    "route_tokens",
    "swiglu_and_quantize_nvfp4_grouped_rows",
];

pub struct RoutedExpertsKernelCubins {
    out_dir: PathBuf,
}

impl RoutedExpertsKernelCubins {
    pub fn of_out_dir() -> Result<Self, RoutedExpertsKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(RoutedExpertsKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), RoutedExpertsKernelBuildScriptError> {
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
                ],
            ]
            .concat(),
        }
        .build(&self.out_dir)
        .map_err(RoutedExpertsKernelBuildScriptError::KernelPackageNotBuilt)
        .and_then(|()| {
            fs::write(
                self.out_dir.join("nvfp4_expert_tile.rs"),
                format!(
                    "Nvfp4ExpertTile {{ mma_warps: {NVFP4_EXPERT_TILE_MMA_WARPS}, rows: {}, warps_with_staging: {} }}",
                    MMA_ACTIVATION_ROWS_PER_FRAGMENT.saturating_mul(NVFP4_EXPERT_TILE_ROW_FRAGMENTS),
                    NVFP4_EXPERT_TILE_MMA_WARPS.saturating_add(MMA_ROW_GRID_TILE_STAGING_WARPS)
                ),
            )
            .map_err(RoutedExpertsKernelBuildScriptError::Nvfp4ExpertTileNotWritten)
        })
        .and_then(|()| {
            fs::write(
                self.out_dir.join("mixture_of_experts_limits.rs"),
                format!(
                    "MixtureOfExpertsLimits {{ max_expert_count: {MAX_EXPERT_COUNT}, max_experts_per_token: {MAX_EXPERTS_PER_TOKEN} }}"
                ),
            )
            .map_err(RoutedExpertsKernelBuildScriptError::MixtureOfExpertsLimitsNotWritten)
        })
    }
}
