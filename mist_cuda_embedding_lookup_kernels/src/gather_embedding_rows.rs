use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::GATHER_EMBEDDING_ROWS_FORMAT;
use crate::constants::GATHER_F32_EMBEDDING_ROWS_FORMAT;
use crate::embedding_gather_format::EmbeddingGatherFormat;
use crate::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GatherEmbeddingRows<TCount = NonZeroU32> {
    pub embedding_rows: CudaDeviceRegion,
    pub embedding_row_count: TCount,
    pub column_count: NonZeroU32,
    pub token_ids: CudaDeviceRegion,
    pub token_count: TCount,
    pub gathered_rows: CudaDeviceRegion,
}

impl<TCount: CountExpression> GatherEmbeddingRows<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> GatherEmbeddingRows {
        let Self {
            embedding_rows,
            embedding_row_count,
            column_count,
            token_ids,
            token_count,
            gathered_rows,
        } = self;

        GatherEmbeddingRows {
            embedding_rows,
            embedding_row_count: embedding_row_count.resolve(counts),
            column_count,
            token_ids,
            token_count: token_count.resolve(counts),
            gathered_rows,
        }
    }
}

impl GatherEmbeddingRows {
    pub(crate) fn validate_gather_embedding_rows(&self) -> Result<(), EmbeddingLookupKernelsError> {
        self.validate_gather(GATHER_EMBEDDING_ROWS_FORMAT)
    }

    pub(crate) fn validate_gather_f32_embedding_rows(
        &self,
    ) -> Result<(), EmbeddingLookupKernelsError> {
        self.validate_gather(GATHER_F32_EMBEDDING_ROWS_FORMAT)
    }

    fn validate_gather(
        &self,
        EmbeddingGatherFormat {
            embedding_element_bytes,
            embedding_rows_argument,
            token_ids_argument,
            gathered_rows_argument,
        }: EmbeddingGatherFormat,
    ) -> Result<(), EmbeddingLookupKernelsError> {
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
                argument: embedding_rows_argument,
                allocation: embedding_rows,
                required_byte_count: checked_region_byte_count(
                    &[embedding_row_count.get(), column_count.get()],
                    embedding_element_bytes,
                ),
            },
            BufferArgumentRequiredBytes {
                argument: token_ids_argument,
                allocation: token_ids,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get()],
                    size_of::<u32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: gathered_rows_argument,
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

impl<TCount> WithoutBuffers for GatherEmbeddingRows<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            embedding_rows: self.embedding_rows.without_buffers(),
            token_ids: self.token_ids.without_buffers(),
            gathered_rows: self.gathered_rows.without_buffers(),
            ..self
        }
    }
}
