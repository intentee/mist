use std::num::NonZeroU32;

use mist_argmax_slice_reduction::highest_vocabulary_logit_row::HighestVocabularyLogitRow;
use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::logit_argmax_buffer_argument::LogitArgmaxBufferArgument;
use crate::logit_argmax_kernels_error::LogitArgmaxKernelsError;

const fn row_slices_filling_resident_threads_up_to_a_slice(
    column_count: NonZeroU32,
    slice_count: NonZeroU32,
    row_count: NonZeroU32,
    resident_thread_capacity: NonZeroU32,
) -> FixedLaunchShape {
    let threads_covering_a_slice =
        FixedLaunchShape::capped_threads(column_count.get().div_ceil(slice_count.get()))
            .next_multiple_of(THREADS_PER_WARP);
    let block_threads_filling_resident_threads = resident_thread_capacity
        .get()
        .div_ceil(
            row_count
                .get()
                .saturating_mul(slice_count.get())
                .saturating_mul(THREADS_PER_WARP),
        )
        .saturating_mul(THREADS_PER_WARP);

    FixedLaunchShape {
        block_count_y: slice_count.get(),
        threads_per_block: if block_threads_filling_resident_threads < threads_covering_a_slice {
            block_threads_filling_resident_threads
        } else {
            threads_covering_a_slice
        },
        row_tiling: RowTiling::Unavailable,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HighestVocabularyLogitRows {
    pub logit_rows: CudaDeviceRegion,
    pub vocabulary_token_bits: CudaDeviceRegion,
    pub row_count: NonZeroU32,
    pub logit_row_width: NonZeroU32,
    pub highest_logits: CudaDeviceRegion,
}

impl HighestVocabularyLogitRows {
    /// # Errors
    ///
    /// Returns the [`LogitArgmaxKernelsError`] of a buffer too small for its logits, token bits or highest logits, or whose required byte count overflows.
    pub fn validate(&self) -> Result<(), LogitArgmaxKernelsError> {
        let &Self {
            logit_rows,
            vocabulary_token_bits,
            row_count,
            logit_row_width,
            highest_logits,
        } = self;
        let [row_count, logit_row_width] = [row_count.get(), logit_row_width.get()];

        [
            BufferArgumentRequiredBytes {
                argument: LogitArgmaxBufferArgument::LogitRows,
                allocation: logit_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count, logit_row_width],
                    size_of::<f32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: LogitArgmaxBufferArgument::VocabularyTokenBits,
                allocation: vocabulary_token_bits,
                required_byte_count: checked_region_byte_count(
                    &[logit_row_width.div_ceil(u32::BITS)],
                    size_of::<u32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: LogitArgmaxBufferArgument::HighestLogits,
                allocation: highest_logits,
                required_byte_count: checked_region_byte_count(
                    &[row_count],
                    HighestVocabularyLogitRow::row_byte_count(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(LogitArgmaxKernelsError::BufferArgumentRejected)
    }

    pub(crate) const fn fixed_launch_shape(
        &self,
        resident_thread_capacity: NonZeroU32,
    ) -> FixedLaunchShape {
        row_slices_filling_resident_threads_up_to_a_slice(
            self.logit_row_width,
            HighestVocabularyLogitRow::slice_count(),
            self.row_count,
            resident_thread_capacity,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::row_slices_filling_resident_threads_up_to_a_slice;

    #[test]
    fn row_slice_blocks_hold_the_fewest_warps_that_fill_the_resident_threads_up_to_a_slice() {
        let threads_of_rows = |row_count: u32| {
            row_slices_filling_resident_threads_up_to_a_slice(
                NonZeroU32::new(248_320).unwrap(),
                NonZeroU32::new(64).unwrap(),
                NonZeroU32::new(row_count).unwrap(),
                NonZeroU32::new(261_120).unwrap(),
            )
            .threads_per_block
        };

        assert_eq!([1, 8, 32, 64].map(threads_of_rows), [1_024, 512, 128, 64]);
    }
}
