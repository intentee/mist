use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_highest_vocabulary_logit_row::highest_vocabulary_logit_row::HighestVocabularyLogitRow;

use crate::buffer_requirement::BufferRequirement;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct HighestVocabularyLogitRows<TCount = NonZeroU32> {
    pub logit_rows: CudaDeviceRegion,
    pub vocabulary_token_bits: CudaDeviceRegion,
    pub row_count: TCount,
    pub logit_row_width: NonZeroU32,
    pub highest_logits: CudaDeviceRegion,
}

impl<TCount: CountExpression> HighestVocabularyLogitRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> HighestVocabularyLogitRows {
        let Self {
            logit_rows,
            vocabulary_token_bits,
            row_count,
            logit_row_width,
            highest_logits,
        } = self;

        HighestVocabularyLogitRows {
            logit_rows,
            vocabulary_token_bits,
            row_count: row_count.resolve(counts),
            logit_row_width,
            highest_logits,
        }
    }
}

impl HighestVocabularyLogitRows {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            logit_rows,
            vocabulary_token_bits,
            row_count,
            logit_row_width,
            highest_logits,
        } = self;
        let [row_count, logit_row_width] = [row_count.get(), logit_row_width.get()];

        [
            BufferRequirement {
                argument: KernelBufferArgument::HighestVocabularyLogitRowsLogitRows,
                allocation: logit_rows,
                required_byte_count: checked_region_byte_count(
                    &[row_count, logit_row_width],
                    size_of::<f32>(),
                ),
            },
            BufferRequirement {
                argument: KernelBufferArgument::HighestVocabularyLogitRowsVocabularyTokenBits,
                allocation: vocabulary_token_bits,
                required_byte_count: checked_region_byte_count(
                    &[logit_row_width.div_ceil(u32::BITS)],
                    size_of::<u32>(),
                ),
            },
            BufferRequirement {
                argument: KernelBufferArgument::HighestVocabularyLogitRowsHighestLogits,
                allocation: highest_logits,
                required_byte_count: checked_region_byte_count(
                    &[row_count],
                    HighestVocabularyLogitRow::row_byte_count(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferRequirement::ensure_satisfied)
    }
}
