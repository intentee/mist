use std::ffi::c_uint;
use std::fmt::Debug;

use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::mma_row_grid_tile::MmaRowGridTile;
use crate::projection_tile_shapes_error::ProjectionTileShapesError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProjectionTile {
    pub rows: c_uint,
    pub warps: c_uint,
    pub columns_per_warp: c_uint,
    pub chunk_input_columns: c_uint,
    pub mma_output_columns_per_warp: c_uint,
    pub mma_k_group_row_bytes: c_uint,
    pub mma_short_tile_rows: c_uint,
    pub mma_tall_tile_rows: c_uint,
    pub mma_row_grid_tile: MmaRowGridTile,
    pub mma_large_row_grid_tile: MmaRowGridTile,
    pub mma_large_row_grid_tile_staged_by_tma: MmaRowGridTile,
    pub mma_row_grid_chunk_input_column_bytes: c_uint,
}

impl ProjectionTile {
    #[must_use]
    pub const fn columns(self) -> c_uint {
        self.warps.saturating_mul(self.columns_per_warp)
    }

    /// # Errors
    ///
    /// Returns [`ProjectionTileShapesError::Nvfp4MmaInputColumnsNotWholeKGroups`] when the input columns of `row_bytes` are not whole k groups of the MMA instruction.
    pub fn ensure_nvfp4_mma_input_columns_whole_k_groups<TKernel: Debug>(
        self,
        kernel: TKernel,
        row_bytes: Nvfp4RowBytes,
    ) -> Result<(), ProjectionTileShapesError<TKernel>> {
        let input_column_count = row_bytes.columns();

        let k_group_input_columns = self
            .mma_k_group_row_bytes
            .saturating_mul(Nvfp4RowBytes::elements_per_packed_byte().get());

        input_column_count
            .get()
            .is_multiple_of(k_group_input_columns)
            .then_some(())
            .ok_or_else(
                || ProjectionTileShapesError::Nvfp4MmaInputColumnsNotWholeKGroups {
                    kernel,
                    input_column_count: input_column_count.get(),
                    k_group_input_columns,
                },
            )
    }
}
