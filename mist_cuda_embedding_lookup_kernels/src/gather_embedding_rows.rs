use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::embedding_lookup_buffer_argument::EmbeddingLookupBufferArgument;
use crate::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GatherEmbeddingRows {
    pub embedding_rows: CudaDeviceRegion,
    pub embedding_row_count: NonZeroU32,
    pub column_count: NonZeroU32,
    pub token_ids: CudaDeviceRegion,
    pub token_count: NonZeroU32,
    pub gathered_rows: CudaDeviceRegion,
}

impl GatherEmbeddingRows {
    pub(crate) fn validate_gather_embedding_rows(&self) -> Result<(), EmbeddingLookupKernelsError> {
        let &Self {
            embedding_rows,
            embedding_row_count,
            column_count,
            token_ids,
            token_count,
            gathered_rows,
        } = self;

        [
            BufferArgumentRequiredBytes {
                argument: EmbeddingLookupBufferArgument::EmbeddingRows,
                allocation: embedding_rows,
                required_byte_count: checked_region_byte_count(
                    &[embedding_row_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: EmbeddingLookupBufferArgument::TokenIds,
                allocation: token_ids,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get()],
                    size_of::<u32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: EmbeddingLookupBufferArgument::GatheredRows,
                allocation: gathered_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(EmbeddingLookupKernelsError::BufferArgumentRejected)
    }
}
