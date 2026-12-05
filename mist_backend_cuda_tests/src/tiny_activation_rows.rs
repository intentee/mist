use mist_synthetic_safetensors_shard::safetensors_shard_contents::SafetensorsShardContents;

use crate::cuda_backend_tests_error::CudaBackendTestsError;

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of an embedding whose bytes the shard cannot give (it does not hold it, its entry does not parse, or its data lies outside the shard) or of a token id past its rows.
pub fn tiny_activation_rows(
    contents: &SafetensorsShardContents,
    embedding_tensor_name: &str,
    row_byte_count: usize,
    token_ids: &[u32],
) -> Result<Vec<u8>, CudaBackendTestsError> {
    contents
        .tensor_bytes(embedding_tensor_name)
        .map_err(CudaBackendTestsError::EmbeddingBytesNotRead)
        .and_then(|embedding| {
            token_ids
                .iter()
                .map(|&token_id| {
                    usize::try_from(token_id)
                        .ok()
                        .and_then(|row| embedding.chunks_exact(row_byte_count).nth(row))
                        .ok_or(CudaBackendTestsError::TokenIdPastTheEmbedding { token_id })
                })
                .collect::<Result<Vec<&[u8]>, CudaBackendTestsError>>()
                .map(|rows| rows.concat())
        })
}
