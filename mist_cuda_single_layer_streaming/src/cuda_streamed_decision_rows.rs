use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_decision_rows::decision_rows_request::DecisionRowsRequest;
use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_model_variant::model_variant::ModelVariant;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::activation_store_requests::ActivationStoreRequests;
use crate::cuda_activation_store::CudaActivationStore;
use crate::cuda_decision_row_readouts::CudaDecisionRowReadouts;
use crate::cuda_single_layer_runner::CudaSingleLayerRunner;
use crate::cuda_single_layer_streaming_error::CudaSingleLayerStreamingError;

#[derive(Clone, Copy)]
pub struct CudaStreamedDecisionRows<'stream> {
    pub variant: &'stream dyn ModelVariant,
    pub decoder_layout: &'stream DecoderLayout,
    pub checkpoint: &'stream ValidatedSafetensorsCheckpoint,
    pub requests: &'stream [DecisionRowsRequest],
    pub memory_budget_bytes: u64,
    pub interrupted: &'stream AtomicBool,
}

impl CudaStreamedDecisionRows<'_> {
    /// # Errors
    ///
    /// Returns the [`CudaSingleLayerStreamingError`] of an activation store the device cannot hold or gather, of a layer whose single-layer backend or engine step fails, or of a request whose decision rows never complete.
    pub fn readouts(
        &self,
        kernels: CudaKernels,
    ) -> Result<CudaDecisionRowReadouts, CudaSingleLayerStreamingError> {
        ActivationStoreRequests::of_rendered_requests(self.requests).and_then(
            |ActivationStoreRequests {
                 requests,
                 prompt_token_id_of_each_store_row,
             }| {
                self.checkpoint
                    .tensor(&self.decoder_layout.embedding.tensor_name)
                    .map_err(CudaSingleLayerStreamingError::EmbeddingTensorNotLocated)
                    .and_then(|embedding_tensor| {
                        CudaActivationStore::gathered_from_embedding(
                            &kernels,
                            &self.decoder_layout.embedding,
                            embedding_tensor,
                            &prompt_token_id_of_each_store_row,
                        )
                    })
                    .and_then(|store| {
                        self.streamed_through_every_layer(kernels, &requests, &store)
                            .and_then(|output| {
                                store.released(output.kernels.device()).map(|()| output)
                            })
                    })
            },
        )
    }

    fn streamed_through_every_layer(
        &self,
        kernels: CudaKernels,
        requests: &[DecisionRowsRequest],
        store: &CudaActivationStore,
    ) -> Result<CudaDecisionRowReadouts, CudaSingleLayerStreamingError> {
        store
            .with_whole_model_kv_page_size(self.decoder_layout, self.variant.max_context_tokens())
            .and_then(|placement| {
                u64::try_from(store.rows.byte_count)
                    .ok()
                    .and_then(|store_byte_count| {
                        self.memory_budget_bytes.checked_sub(store_byte_count)
                    })
                    .ok_or(
                        CudaSingleLayerStreamingError::BudgetCannotHoldActivationStore {
                            memory_budget_bytes: self.memory_budget_bytes,
                        },
                    )
                    .and_then(|single_layer_memory_budget_bytes| {
                        let runner = CudaSingleLayerRunner {
                            variant: self.variant,
                            single_layer_memory_budget_bytes,
                            requests,
                            activation_row_count: store.row_count,
                        };
                        let forward_pass_purpose =
                            CudaForwardPassPurpose::ActivationStoreAdvanceToNextLayer { placement };

                        (0_usize..)
                            .map_while(|layer_index| {
                                self.decoder_layout.single_layer(layer_index, store.row_count)
                            })
                            .enumerate()
                            .try_fold(
                                CudaDecisionRowReadouts {
                                    kernels,
                                    readout_vectors_of_each_request: Vec::new(),
                                },
                                |CudaDecisionRowReadouts { kernels, .. },
                                 (layer_index, single_layer_layout)| {
                                    self.streamed_through_layer(
                                        &runner,
                                        kernels,
                                        layer_index,
                                        single_layer_layout,
                                        forward_pass_purpose,
                                    )
                                },
                            )
                    })
            })
    }

    fn streamed_through_layer(
        &self,
        runner: &CudaSingleLayerRunner<'_>,
        kernels: CudaKernels,
        layer_index: usize,
        single_layer_layout: DecoderLayout,
        forward_pass_purpose: CudaForwardPassPurpose,
    ) -> Result<CudaDecisionRowReadouts, CudaSingleLayerStreamingError> {
        (!self.interrupted.load(Ordering::Relaxed))
            .then_some(())
            .ok_or(CudaSingleLayerStreamingError::Interrupted { layer_index })
            .and_then(|()| {
                runner
                    .run(
                        kernels,
                        &CudaModelWeights {
                            decoder_layout: single_layer_layout,
                            checkpoints: vec![self.checkpoint.clone()],
                        },
                        forward_pass_purpose,
                    )
                    .map_err(|source| {
                        CudaSingleLayerStreamingError::ActivationsNotStreamedThroughLayer {
                            layer_index,
                            source: Box::new(source),
                        }
                    })
            })
    }
}
