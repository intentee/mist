use std::env;
use std::fs;
use std::path::PathBuf;

use mist_cuda_build::cuda_kernel_package::CudaKernelPackage;
use mist_cuda_build::cuda_toolkit::CudaToolkit;
use mist_cuda_build::macro_definition::MacroDefinition;

use crate::quantization_calibration_kernel_build_script_error::QuantizationCalibrationKernelBuildScriptError;

/// Columns of one Gram accumulation tile: two staged 16-row x 64-column f32 tiles take 8 KiB of the 48 KiB of static shared memory of a thread block.
const GRAM_TILE_COLUMNS: u32 = 64;
/// Rows of the token chunk a Gram accumulation tile stages at once.
const GRAM_STAGED_ROWS: u32 = 16;
/// Threads along each side of a Gram accumulation tile: 16 x 16 threads each own a 4 x 4 block of the 64 x 64 tile.
const GRAM_THREADS_PER_TILE_SIDE: u32 = 16;
const KERNEL_NAMES: [&str; 3] = [
    "accumulate_running_absolute_maximum_of_rows",
    "accumulate_upper_triangle_of_column_gram",
    "scatter_rows",
];

pub struct QuantizationCalibrationKernelCubins {
    out_dir: PathBuf,
}

impl QuantizationCalibrationKernelCubins {
    pub fn of_out_dir() -> Result<Self, QuantizationCalibrationKernelBuildScriptError> {
        env::var_os("OUT_DIR")
            .map(|out_dir| Self {
                out_dir: PathBuf::from(out_dir),
            })
            .ok_or(QuantizationCalibrationKernelBuildScriptError::OutDirNotSet)
    }

    pub fn compile(&self) -> Result<(), QuantizationCalibrationKernelBuildScriptError> {
        CudaKernelPackage {
            kernel_names: KERNEL_NAMES.to_vec(),
            system_include_directories: Vec::new(),
            macro_definitions: vec![
                MacroDefinition {
                    name: "MIST_GRAM_TILE_COLUMNS".to_owned(),
                    value: i64::from(GRAM_TILE_COLUMNS),
                },
                MacroDefinition {
                    name: "MIST_GRAM_STAGED_ROWS".to_owned(),
                    value: i64::from(GRAM_STAGED_ROWS),
                },
                MacroDefinition {
                    name: "MIST_GRAM_THREADS_PER_TILE_SIDE".to_owned(),
                    value: i64::from(GRAM_THREADS_PER_TILE_SIDE),
                },
            ],
        }
        .build(CudaToolkit::Cuda13_2, &self.out_dir)
        .map_err(QuantizationCalibrationKernelBuildScriptError::KernelPackageNotBuilt)
        .and_then(|()| {
            fs::write(
                self.out_dir.join("column_gram_kernel_shapes.rs"),
                format!(
                    "ColumnGramKernelShapes {{ tile_columns: {GRAM_TILE_COLUMNS}, threads_per_block: {} }}",
                    GRAM_THREADS_PER_TILE_SIDE.saturating_mul(GRAM_THREADS_PER_TILE_SIDE)
                ),
            )
            .map_err(QuantizationCalibrationKernelBuildScriptError::ColumnGramKernelShapesNotWritten)
        })
    }
}
