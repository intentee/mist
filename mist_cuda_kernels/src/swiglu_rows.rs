use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::token_row_columns::TokenRowColumns;

#[derive(Clone, Copy, Debug)]
pub struct SwigluRows<TCount = NonZeroU32> {
    pub gate: TokenRowColumns,
    pub up: TokenRowColumns,
    pub row_count: TCount,
    pub column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> SwigluRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> SwigluRows {
        let Self {
            gate,
            up,
            row_count,
            column_count,
            output_rows,
        } = self;

        SwigluRows {
            gate,
            up,
            row_count: row_count.resolve(counts),
            column_count,
            output_rows,
        }
    }
}

impl SwigluRows {
    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        let &Self {
            gate,
            up,
            row_count,
            column_count,
            output_rows,
        } = self;
        let FixedLaunchShape {
            block_count_y: column_block_count,
            ..
        } = fixed_shape;

        (column_block_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(CudaKernelsError::SwigluRowsColumnBlocksPastGridLimit {
                column_block_count,
                max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
            })
            .and_then(|()| {
                gate.ensure_holds(
                    KernelBufferArgument::SwigluRowsGateRows,
                    row_count,
                    u64::from(column_count.get()),
                    size_of::<u16>(),
                )
            })
            .and_then(|()| {
                up.ensure_holds(
                    KernelBufferArgument::SwigluRowsUpRows,
                    row_count,
                    u64::from(column_count.get()),
                    size_of::<u16>(),
                )
            })
            .and_then(|()| {
                BufferRequirement {
                    argument: KernelBufferArgument::SwigluRowsOutputRows,
                    allocation: output_rows,
                    required_byte_count: checked_region_byte_count(
                        &[row_count.get(), column_count.get()],
                        size_of::<u16>(),
                    ),
                }
                .ensure_satisfied()
            })
    }
}
