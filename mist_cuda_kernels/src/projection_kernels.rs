use crate::cuda_kernel::CudaKernel;
use crate::mma_row_grid_tile::MmaRowGridTile;
use crate::mma_tall_tiles_call_rows::MmaTallTilesCallRows;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionKernels {
    RowsAndRowTiles {
        rows_kernel: CudaKernel,
        row_tiles_kernel: CudaKernel,
    },
    MmaTiles {
        short_tiles_kernel: CudaKernel,
        tall_tiles_kernel: CudaKernel,
        row_grid_tiles_kernel: CudaKernel,
        row_grid_tile: MmaRowGridTile,
        tall_tiles_call_rows: MmaTallTilesCallRows,
    },
}

impl ProjectionKernels {
    pub(crate) const fn kernel_with_most_output_column_blocks(self) -> CudaKernel {
        match self {
            Self::RowsAndRowTiles { rows_kernel, .. } => rows_kernel,
            Self::MmaTiles {
                short_tiles_kernel, ..
            } => short_tiles_kernel,
        }
    }
}
