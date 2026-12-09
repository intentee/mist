use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_tokenized_decision_request::decision_rows_request::DecisionRowsRequest;
use mist_transformer_decoder_tensor_inventory::embedding_layout::EmbeddingLayout;

use crate::activation_store_requests::ActivationStoreRequests;
use crate::cuda_activation_store::CudaActivationStore;
use crate::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;

#[derive(Debug)]
pub struct CudaActivationStoreOfRequests {
    pub store: CudaActivationStore,
    pub store_row_requests: Vec<DecisionRowsRequest>,
}

impl CudaActivationStoreOfRequests {
    /// # Errors
    ///
    /// Returns the [`CudaSingleLayerStreamingError`] of rendered requests that exceed 32-bit store rows, of a checkpoint without the embedding, or of an embedding the device cannot hold or gather.
    pub fn gathered(
        kernels: &KernelFamilies,
        embedding: &EmbeddingLayout,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        rendered_requests: &[DecisionRowsRequest],
    ) -> Result<Self, CudaSingleLayerStreamingError> {
        ActivationStoreRequests::of_rendered_requests(rendered_requests).and_then(
            |ActivationStoreRequests {
                 store_row_requests,
                 prompt_token_id_of_each_store_row,
             }| {
                checkpoint
                    .tensor(&embedding.tensor_name)
                    .map_err(CudaSingleLayerStreamingError::EmbeddingTensorNotLocated)
                    .and_then(|embedding_tensor| {
                        CudaActivationStore::gathered_from_embedding(
                            kernels,
                            embedding,
                            embedding_tensor,
                            &prompt_token_id_of_each_store_row,
                        )
                    })
                    .map(|store| Self {
                        store,
                        store_row_requests,
                    })
            },
        )
    }
}
