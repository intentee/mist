use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProjectionTileShapesError<TKernel> {
    #[error(
        "the operands of {kernel:?} do not start on the 16-byte boundaries its tensor-core tiles stage from"
    )]
    MmaOperandsNotOnSixteenByteBoundaries { kernel: TKernel },
    #[error(
        "{kernel:?} reads whole k groups of {k_group_input_columns} input columns, which do not divide {input_column_count} input columns"
    )]
    Nvfp4MmaInputColumnsNotWholeKGroups {
        kernel: TKernel,
        input_column_count: u32,
        k_group_input_columns: u32,
    },
    #[error(
        "{kernel:?} needs {output_column_block_count} blocks of output columns, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    OutputColumnBlocksPastGridLimit {
        kernel: TKernel,
        output_column_block_count: u32,
        max_grid_block_count_y: u32,
    },
}
