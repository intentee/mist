use std::env;
use std::fs;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::macro_definition::MacroDefinition;
use mist_gptq_hessian_conditioning::constants::CHOLESKY_BLOCK_COLUMNS;

use crate::gptq_kernel_build_script_error::GptqKernelBuildScriptError;

/// Threads of a Cholesky panel block, one per panel column: 8 warps.
const CHOLESKY_PANEL_THREADS_PER_BLOCK: u32 = 256;
/// Columns of one trailing-update tile of the Cholesky factorization: two staged 64 x 64 f32 panel tiles take 32 KiB of the 48 KiB of static shared memory of a thread block.
const CHOLESKY_TRAILING_TILE_COLUMNS: u32 = 64;
/// Threads along each side of a Cholesky trailing-update tile: 16 x 16 threads each own a 4 x 4 block of the 64 x 64 tile.
const CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE: u32 = 16;
/// Threads of a GPTQ block sweep, one per weight row: 8 warps.
const GPTQ_SWEEP_THREADS_PER_BLOCK: u32 = 256;
/// Positions and rows of one GPTQ pending-update tile: staged 64 x 64 f32 Cholesky-factor and working-weight tiles take 32 KiB of the 48 KiB of static shared memory of a thread block.
const GPTQ_PENDING_UPDATE_TILE_SIDE: u32 = 64;
/// Block positions a GPTQ pending-update tile stages at once, the side of its staged tiles.
const GPTQ_PENDING_UPDATE_STAGED_BLOCK_POSITIONS: u32 = 64;
/// Threads along each side of a GPTQ pending-update tile: 16 x 16 threads each own a 4 x 4 block of the 64 x 64 tile.
const GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE: u32 = 16;
/// Threads of a block rounding doubles to floats, one per element: `max_threads_per_block` = 1024 of the traits CUDA 13.2's CCCL gives compute capability 12.0 (`cuda/__device/arch_traits.h`, `__common_arch_traits`).
const ROUND_DOUBLES_THREADS_PER_BLOCK: u32 = 1_024;
const KERNEL_NAMES: [&str; 7] = [
    "accumulate_gptq_block_errors_into_pending_updates",
    "factor_cholesky_diagonal_block",
    "round_doubles_to_floats",
    "solve_cholesky_panel",
    "sweep_gptq_column_block_to_fp8_e4m3",
    "sweep_gptq_column_block_to_nvfp4",
    "update_cholesky_trailing_rows",
];

pub struct GptqKernelCubins {
    out_dir: PathBuf,
}

impl GptqKernelCubins {
    pub fn of_out_dir() -> Result<Self, GptqKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(GptqKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), GptqKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            system_include_directories: Vec::new(),
            macro_definitions: Self::macro_definitions(),
        }
        .build(CudaToolkit::Cuda13_2, &self.out_dir)
        .map_err(GptqKernelBuildScriptError::KernelPackageNotBuilt)
        .and_then(|()| self.write_gptq_kernel_shapes())
    }

    fn cholesky_block_columns() -> u32 {
        u32::from(CHOLESKY_BLOCK_COLUMNS.get())
    }

    fn macro_definitions() -> Vec<MacroDefinition> {
        vec![
            MacroDefinition {
                name: "MIST_CHOLESKY_BLOCK_COLUMNS".to_owned(),
                value: i64::from(Self::cholesky_block_columns()),
            },
            MacroDefinition {
                name: "MIST_CHOLESKY_TRAILING_TILE_COLUMNS".to_owned(),
                value: i64::from(CHOLESKY_TRAILING_TILE_COLUMNS),
            },
            MacroDefinition {
                name: "MIST_CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE".to_owned(),
                value: i64::from(CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE),
            },
            MacroDefinition {
                name: "MIST_GPTQ_PENDING_UPDATE_TILE_SIDE".to_owned(),
                value: i64::from(GPTQ_PENDING_UPDATE_TILE_SIDE),
            },
            MacroDefinition {
                name: "MIST_GPTQ_PENDING_UPDATE_STAGED_BLOCK_POSITIONS".to_owned(),
                value: i64::from(GPTQ_PENDING_UPDATE_STAGED_BLOCK_POSITIONS),
            },
            MacroDefinition {
                name: "MIST_GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE".to_owned(),
                value: i64::from(GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE),
            },
        ]
    }

    fn write_gptq_kernel_shapes(&self) -> Result<(), GptqKernelBuildScriptError> {
        fs::write(
            self.out_dir.join("gptq_kernel_shapes.rs"),
            format!(
                "GptqKernelShapes {{ cholesky_block_columns: {}, cholesky_panel_threads_per_block: {CHOLESKY_PANEL_THREADS_PER_BLOCK}, cholesky_trailing_tile_columns: {CHOLESKY_TRAILING_TILE_COLUMNS}, cholesky_trailing_threads_per_block: {}, gptq_sweep_threads_per_block: {GPTQ_SWEEP_THREADS_PER_BLOCK}, gptq_pending_update_tile_side: {GPTQ_PENDING_UPDATE_TILE_SIDE}, gptq_pending_update_threads_per_block: {}, round_doubles_threads_per_block: {ROUND_DOUBLES_THREADS_PER_BLOCK} }}",
                Self::cholesky_block_columns(),
                CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE
                    .saturating_mul(CHOLESKY_TRAILING_THREADS_PER_TILE_SIDE),
                GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE
                    .saturating_mul(GPTQ_PENDING_UPDATE_THREADS_PER_TILE_SIDE)
            ),
        )
        .map_err(GptqKernelBuildScriptError::GptqKernelShapesNotWritten)
    }
}
