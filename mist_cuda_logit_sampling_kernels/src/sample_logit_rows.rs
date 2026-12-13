use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::PASS1_PARTIAL_BYTE_COUNT;
use crate::constants::ROW_SAMPLING_CONFIG_BYTE_COUNT;
use crate::constants::SAMPLED_LOGIT_RECORD_BYTE_COUNT;
use crate::constants::SAMPLING_PASS1_MAX_SPLIT_COUNT;
use crate::constants::SAMPLING_SPLIT_MAX_ROWS;
use crate::constants::SAMPLING_SPLIT_MIN_VOCAB_WIDTH;
use crate::logit_sampling_buffer_argument::LogitSamplingBufferArgument;
use crate::logit_sampling_kernels_error::LogitSamplingKernelsError;

#[derive(Clone, Copy, Debug)]
pub struct SampleLogitRows {
    pub logit_rows: CudaDeviceRegion,
    pub vocabulary_token_bits: CudaDeviceRegion,
    pub row_allowed_bitmasks: CudaDeviceRegion,
    pub row_disallowed_token_ids: CudaDeviceRegion,
    pub row_configs: CudaDeviceRegion,
    pub pass1_partials: CudaDeviceRegion,
    pub row_count: NonZeroU32,
    pub logit_row_width: NonZeroU32,
    pub sampled_records: CudaDeviceRegion,
}

impl SampleLogitRows {
    /// # Errors
    ///
    /// Returns [`LogitSamplingKernelsError::BufferArgumentRejected`] when any buffer is smaller
    /// than required by `row_count` and `logit_row_width` or its byte count overflows.
    pub fn validate(&self) -> Result<(), LogitSamplingKernelsError> {
        let &Self {
            logit_rows,
            vocabulary_token_bits,
            row_allowed_bitmasks,
            row_disallowed_token_ids,
            row_configs,
            pass1_partials,
            row_count,
            logit_row_width,
            sampled_records,
        } = self;
        let rows = row_count.get();
        let width = logit_row_width.get();
        let bitmask_words = width.div_ceil(u32::BITS);

        [
            BufferArgumentRequiredBytes {
                argument: LogitSamplingBufferArgument::LogitRows,
                allocation: logit_rows,
                required_byte_count: checked_region_byte_count(&[rows, width], size_of::<f32>()),
            },
            BufferArgumentRequiredBytes {
                argument: LogitSamplingBufferArgument::VocabularyTokenBits,
                allocation: vocabulary_token_bits,
                required_byte_count: checked_region_byte_count(&[bitmask_words], size_of::<u32>()),
            },
            BufferArgumentRequiredBytes {
                argument: LogitSamplingBufferArgument::RowAllowedBitmasks,
                allocation: row_allowed_bitmasks,
                required_byte_count: checked_region_byte_count(
                    &[rows, bitmask_words],
                    size_of::<u32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: LogitSamplingBufferArgument::RowDisallowedTokenIds,
                allocation: row_disallowed_token_ids,
                required_byte_count: checked_region_byte_count(&[1], size_of::<u32>()),
            },
            BufferArgumentRequiredBytes {
                argument: LogitSamplingBufferArgument::RowConfigs,
                allocation: row_configs,
                required_byte_count: checked_region_byte_count(
                    &[rows],
                    ROW_SAMPLING_CONFIG_BYTE_COUNT,
                ),
            },
            BufferArgumentRequiredBytes {
                argument: LogitSamplingBufferArgument::Pass1Partials,
                allocation: pass1_partials,
                required_byte_count: checked_region_byte_count(
                    &[rows, SAMPLING_PASS1_MAX_SPLIT_COUNT],
                    PASS1_PARTIAL_BYTE_COUNT,
                ),
            },
            BufferArgumentRequiredBytes {
                argument: LogitSamplingBufferArgument::SampledRecords,
                allocation: sampled_records,
                required_byte_count: checked_region_byte_count(
                    &[rows],
                    SAMPLED_LOGIT_RECORD_BYTE_COUNT,
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(LogitSamplingKernelsError::BufferArgumentRejected)
    }

    pub(crate) const fn pass1_split_count(&self) -> u32 {
        if self.row_count.get() <= SAMPLING_SPLIT_MAX_ROWS
            && self.logit_row_width.get() >= SAMPLING_SPLIT_MIN_VOCAB_WIDTH
        {
            SAMPLING_PASS1_MAX_SPLIT_COUNT
        } else {
            1
        }
    }
}
