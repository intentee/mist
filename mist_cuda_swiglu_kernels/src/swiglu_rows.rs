use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::constants::MAX_GRID_BLOCK_COUNT_Y;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::constants::BF16_ELEMENTS_PER_VECTOR_ACCESS;
use mist_cuda_kernel_buffer_argument_checks::row_buffer_sixteen_byte_access_check::RowBufferSixteenByteAccessCheck;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;

use crate::swiglu_buffer_argument::SwigluBufferArgument;
use crate::swiglu_kernels_error::SwigluKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SwigluRows {
    pub gate: TokenRowColumns,
    pub up: TokenRowColumns,
    pub token_count: NonZeroU32,
    pub column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl SwigluRows {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        FixedLaunchShape::blocks_of_one_warp_per_scheduler(
            self.column_count.div_ceil(BF16_ELEMENTS_PER_VECTOR_ACCESS),
        )
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), SwigluKernelsError> {
        let FixedLaunchShape {
            block_count_y: column_block_count,
            ..
        } = fixed_shape;

        (column_block_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(SwigluKernelsError::SwigluRowsColumnBlocksPastGridLimit {
                column_block_count,
                max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
            })
            .and_then(|()| self.ensure_vector_loads())
            .and_then(|()| self.ensure_buffers())
    }

    fn ensure_buffers(&self) -> Result<(), SwigluKernelsError> {
        let &Self {
            gate,
            up,
            token_count,
            column_count,
            output_rows,
        } = self;

        gate.ensure_holds(
            SwigluBufferArgument::SwigluRowsGateRows,
            token_count,
            u64::from(column_count.get()),
            size_of::<u16>(),
        )
        .map_err(SwigluKernelsError::BufferArgumentRejected)
        .and_then(|()| {
            up.ensure_holds(
                SwigluBufferArgument::SwigluRowsUpRows,
                token_count,
                u64::from(column_count.get()),
                size_of::<u16>(),
            )
            .map_err(SwigluKernelsError::BufferArgumentRejected)
        })
        .and_then(|()| {
            BufferArgumentRequiredBytes {
                argument: SwigluBufferArgument::SwigluRowsOutputRows,
                allocation: output_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            }
            .ensure_satisfied()
            .map_err(SwigluKernelsError::BufferArgumentRejected)
        })
    }

    fn ensure_vector_loads(&self) -> Result<(), SwigluKernelsError> {
        let &Self {
            gate,
            up,
            column_count,
            output_rows,
            ..
        } = self;
        let argument_not_vector_aligned =
            |argument| SwigluKernelsError::SwigluRowsArgumentNotVectorAligned { argument };

        column_count
            .get()
            .is_multiple_of(BF16_ELEMENTS_PER_VECTOR_ACCESS.get())
            .then_some(())
            .ok_or_else(
                || SwigluKernelsError::SwigluRowsColumnCountNotWholeVectors {
                    column_count: column_count.get(),
                    columns_per_vector: BF16_ELEMENTS_PER_VECTOR_ACCESS.get(),
                },
            )
            .and_then(|()| {
                gate.admits_sixteen_byte_access(size_of::<u16>())
                    .then_some(())
                    .ok_or_else(|| {
                        argument_not_vector_aligned(SwigluBufferArgument::SwigluRowsGateRows)
                    })
            })
            .and_then(|()| {
                up.admits_sixteen_byte_access(size_of::<u16>())
                    .then_some(())
                    .ok_or_else(|| {
                        argument_not_vector_aligned(SwigluBufferArgument::SwigluRowsUpRows)
                    })
            })
            .and_then(|()| {
                RowBufferSixteenByteAccessCheck {
                    rows: output_rows,
                    row_element_count: column_count,
                    element_byte_count: size_of::<u16>(),
                }
                .admits_sixteen_byte_access()
                .then_some(())
                .ok_or_else(|| {
                    argument_not_vector_aligned(SwigluBufferArgument::SwigluRowsOutputRows)
                })
            })
    }
}
