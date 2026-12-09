use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::MAX_GRID_BLOCK_COUNT_Y;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::BF16_ELEMENTS_PER_VECTOR_LOAD;
use crate::constants::PROJECTION_TILE;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::token_row_columns::TokenRowColumns;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SwigluRows<TCount = NonZeroU32> {
    pub gate: TokenRowColumns,
    pub up: TokenRowColumns,
    pub token_count: TCount,
    pub column_count: NonZeroU32,
    pub output_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> SwigluRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> SwigluRows {
        let Self {
            gate,
            up,
            token_count,
            column_count,
            output_rows,
        } = self;

        SwigluRows {
            gate,
            up,
            token_count: token_count.resolve(counts),
            column_count,
            output_rows,
        }
    }
}

impl<TCount> SwigluRows<TCount> {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        FixedLaunchShape::blocks_of_one_warp_per_scheduler(
            self.column_count.div_ceil(BF16_ELEMENTS_PER_VECTOR_LOAD),
        )
    }
}

impl SwigluRows {
    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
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
            .and_then(|()| self.ensure_vector_loads())
            .and_then(|()| self.ensure_buffers())
    }

    fn ensure_buffers(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            gate,
            up,
            token_count,
            column_count,
            output_rows,
        } = self;

        gate.ensure_holds(
            KernelBufferArgument::SwigluRowsGateRows,
            token_count,
            u64::from(column_count.get()),
            size_of::<u16>(),
        )
        .and_then(|()| {
            up.ensure_holds(
                KernelBufferArgument::SwigluRowsUpRows,
                token_count,
                u64::from(column_count.get()),
                size_of::<u16>(),
            )
        })
        .and_then(|()| {
            BufferRequirement {
                argument: KernelBufferArgument::SwigluRowsOutputRows,
                allocation: output_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            }
            .ensure_satisfied()
        })
    }

    fn ensure_vector_loads(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            gate,
            up,
            column_count,
            output_rows,
            ..
        } = self;
        let argument_not_vector_aligned =
            |argument| CudaKernelsError::SwigluRowsArgumentNotVectorAligned { argument };

        column_count
            .get()
            .is_multiple_of(BF16_ELEMENTS_PER_VECTOR_LOAD.get())
            .then_some(())
            .ok_or_else(|| CudaKernelsError::SwigluRowsColumnCountNotWholeVectors {
                column_count: column_count.get(),
                columns_per_vector: BF16_ELEMENTS_PER_VECTOR_LOAD.get(),
            })
            .and_then(|()| {
                gate.admits_vector_loads(size_of::<u16>())
                    .then_some(())
                    .ok_or_else(|| {
                        argument_not_vector_aligned(KernelBufferArgument::SwigluRowsGateRows)
                    })
            })
            .and_then(|()| {
                up.admits_vector_loads(size_of::<u16>())
                    .then_some(())
                    .ok_or_else(|| {
                        argument_not_vector_aligned(KernelBufferArgument::SwigluRowsUpRows)
                    })
            })
            .and_then(|()| {
                PROJECTION_TILE
                    .admits_vector_loads(output_rows, column_count, size_of::<u16>())
                    .then_some(())
                    .ok_or_else(|| {
                        argument_not_vector_aligned(KernelBufferArgument::SwigluRowsOutputRows)
                    })
            })
    }
}

impl<TCount> WithoutBuffers for SwigluRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            gate: self.gate.without_buffers(),
            up: self.up.without_buffers(),
            output_rows: self.output_rows.without_buffers(),
            ..self
        }
    }
}
