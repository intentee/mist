use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct RotateHeads<TCount = NonZeroU32> {
    pub heads: CudaDeviceRegion,
    pub positions: CudaDeviceRegion,
    pub inverse_frequencies: CudaDeviceRegion,
    pub token_count: TCount,
    pub head_count: NonZeroU32,
    pub head_column_count: NonZeroU32,
    pub rotated_pair_count: NonZeroU32,
}

impl<TCount: CountExpression> RotateHeads<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Values) -> RotateHeads {
        let Self {
            heads,
            positions,
            inverse_frequencies,
            token_count,
            head_count,
            head_column_count,
            rotated_pair_count,
        } = self;

        RotateHeads {
            heads,
            positions,
            inverse_frequencies,
            token_count: token_count.resolve(counts),
            head_count,
            head_column_count,
            rotated_pair_count,
        }
    }
}

impl RotateHeads {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            heads,
            positions,
            inverse_frequencies,
            token_count,
            head_count,
            head_column_count,
            rotated_pair_count,
        } = self;

        let token_count = token_count.get();
        let head_count = head_count.get();
        let head_column_count = head_column_count.get();
        let rotated_pair_count = rotated_pair_count.get();

        (head_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(CudaKernelsError::RotateHeadsHeadCountPastGridLimit {
                head_count,
                max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
            })
            .and_then(|()| {
                (rotated_pair_count <= MAX_THREADS_PER_BLOCK)
                    .then_some(())
                    .ok_or(CudaKernelsError::RotateHeadsRotatedPairsPastBlockLimit {
                        rotated_pair_count,
                        max_threads_per_block: MAX_THREADS_PER_BLOCK,
                    })
            })
            .and_then(|()| {
                rotated_pair_count
                    .checked_mul(2)
                    .filter(|&rotated_column_count| rotated_column_count <= head_column_count)
                    .map(|_| ())
                    .ok_or(CudaKernelsError::RotateHeadsRotatedColumnsPastHead {
                        rotated_pair_count,
                        head_column_count,
                    })
            })
            .and_then(|()| {
                BufferRequirement {
                    argument: KernelBufferArgument::RotateHeadsHeads,
                    allocation: heads,
                    required_byte_count: checked_region_byte_count(
                        &[token_count, head_count, head_column_count],
                        size_of::<u16>(),
                    ),
                }
                .ensure_satisfied()
            })
            .and_then(|()| {
                BufferRequirement {
                    argument: KernelBufferArgument::RotateHeadsPositions,
                    allocation: positions,
                    required_byte_count: checked_region_byte_count(
                        &[token_count],
                        size_of::<u32>(),
                    ),
                }
                .ensure_satisfied()
            })
            .and_then(|()| {
                BufferRequirement {
                    argument: KernelBufferArgument::RotateHeadsInverseFrequencies,
                    allocation: inverse_frequencies,
                    required_byte_count: checked_region_byte_count(
                        &[rotated_pair_count],
                        size_of::<f64>(),
                    ),
                }
                .ensure_satisfied()
            })
    }
}
