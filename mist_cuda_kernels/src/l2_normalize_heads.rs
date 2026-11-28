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
pub struct L2NormalizeHeads<TCount = NonZeroU32> {
    pub input_columns: TokenRowColumns,
    pub token_count: TCount,
    pub head_count: NonZeroU32,
    pub head_column_count: NonZeroU32,
    pub epsilon: f64,
    pub scale: f64,
    pub output_heads: CudaDeviceRegion,
}

impl<TCount: CountExpression> L2NormalizeHeads<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> L2NormalizeHeads {
        let Self {
            input_columns,
            token_count,
            head_count,
            head_column_count,
            epsilon,
            scale,
            output_heads,
        } = self;

        L2NormalizeHeads {
            input_columns,
            token_count: token_count.resolve(counts),
            head_count,
            head_column_count,
            epsilon,
            scale,
            output_heads,
        }
    }
}

impl L2NormalizeHeads {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            input_columns,
            token_count,
            head_count,
            head_column_count,
            output_heads,
            ..
        } = self;
        let [head_count, head_column_count] = [head_count.get(), head_column_count.get()];

        (head_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(CudaKernelsError::L2NormalizeHeadsHeadCountPastGridLimit {
                head_count,
                max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
            })
            .and_then(|()| {
                input_columns.ensure_holds(
                    KernelBufferArgument::L2NormalizeHeadsInputRows,
                    token_count,
                    u64::from(head_count).saturating_mul(u64::from(head_column_count)),
                    size_of::<u16>(),
                )
            })
            .and_then(|()| {
                BufferRequirement {
                    argument: KernelBufferArgument::L2NormalizeHeadsOutputHeads,
                    allocation: output_heads,
                    required_byte_count: checked_region_byte_count(
                        &[token_count.get(), head_count, head_column_count],
                        size_of::<u16>(),
                    ),
                }
                .ensure_satisfied()
            })
    }
}
