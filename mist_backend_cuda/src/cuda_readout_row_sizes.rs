use mist_transformer_decoder_tensor_inventory::embedding_layout::EmbeddingLayout;

use crate::cuda_backend_error::CudaBackendError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaReadoutRowSizes {
    pub hidden_width: usize,
    pub hidden_row_byte_count: usize,
    pub vocabulary_width: usize,
    pub logit_row_byte_count: usize,
}

impl CudaReadoutRowSizes {
    pub fn of_embedding_layout(
        EmbeddingLayout {
            row_count, width, ..
        }: &EmbeddingLayout,
    ) -> Result<Self, CudaBackendError> {
        usize::try_from(width.get())
            .and_then(|hidden_width| {
                usize::try_from(row_count.get()).map(|vocabulary_width| Self {
                    hidden_width,
                    hidden_row_byte_count: hidden_width.saturating_mul(size_of::<u16>()),
                    vocabulary_width,
                    logit_row_byte_count: vocabulary_width.saturating_mul(size_of::<f32>()),
                })
            })
            .map_err(CudaBackendError::WidthExceedsUsize)
    }
}
