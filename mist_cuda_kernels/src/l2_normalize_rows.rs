use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::token_row_columns::TokenRowColumns;

#[derive(Clone, Copy, Debug)]
pub struct L2NormalizeRows<TCount = NonZeroU32> {
    pub input_columns: TokenRowColumns,
    pub token_count: TCount,
    pub rows_per_token: NonZeroU32,
    pub column_count: NonZeroU32,
    pub epsilon: f64,
    pub scale: f64,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> L2NormalizeRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> L2NormalizeRows {
        let Self {
            input_columns,
            token_count,
            rows_per_token,
            column_count,
            epsilon,
            scale,
            output_rows,
        } = self;

        L2NormalizeRows {
            input_columns,
            token_count: token_count.resolve(counts),
            rows_per_token,
            column_count,
            epsilon,
            scale,
            output_rows,
        }
    }
}

impl L2NormalizeRows {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            input_columns,
            token_count,
            rows_per_token,
            column_count,
            output_rows,
            ..
        } = self;
        let [rows_per_token, column_count] = [rows_per_token.get(), column_count.get()];

        (rows_per_token <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(CudaKernelsError::L2NormalizeRowsRowsPerTokenPastGridLimit {
                rows_per_token,
                max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
            })
            .and_then(|()| {
                input_columns.ensure_holds(
                    KernelBufferArgument::L2NormalizeRowsInputRows,
                    token_count,
                    u64::from(rows_per_token).saturating_mul(u64::from(column_count)),
                )
            })
            .and_then(|()| {
                BufferRequirement {
                    argument: KernelBufferArgument::L2NormalizeRowsOutputRows,
                    allocation: output_rows,
                    required_byte_count: checked_region_byte_count(
                        &[token_count.get(), rows_per_token, column_count],
                        size_of::<u16>(),
                    ),
                }
                .ensure_satisfied()
            })
    }
}
