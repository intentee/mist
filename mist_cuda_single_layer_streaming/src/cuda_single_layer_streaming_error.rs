use std::num::NonZeroU32;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_serving_capacity_plan::capacity_plan_error::CapacityPlanError;

#[derive(Debug, Error)]
pub enum CudaSingleLayerStreamingError {
    #[error("the rendered requests exceed 32-bit activation store row indices")]
    ActivationRowsExceedU32(#[source] TryFromIntError),
    #[error("the activation store of {row_count} rows does not fit usize bytes")]
    ActivationStoreByteCountOverflow { row_count: NonZeroU32 },
    #[error("the device cannot allocate the activation store")]
    ActivationStoreNotAllocated(#[source] CudaDriverError),
    #[error("the device does not free the activation store")]
    ActivationStoreNotFreed(#[source] CudaDriverError),
    #[error("the decision rows of request {request_index} never complete")]
    DecisionRowsNotCompleted { request_index: usize },
    #[error("the embedding cannot be read from its checkpoint")]
    EmbeddingNotRead(#[source] SafetensorsCheckpointError),
    #[error("the device does not free the uploaded embedding")]
    EmbeddingNotFreed(#[source] CudaDriverError),
    #[error("the embedding cannot be uploaded")]
    EmbeddingNotUploaded(#[source] CudaDriverError),
    #[error("the embedding rows of the prompt tokens cannot be gathered")]
    EmbeddingRowsNotGathered(#[source] EmbeddingLookupKernelsError),
    #[error("the checkpoint holds no embedding tensor of the decoder layout")]
    EmbeddingTensorNotLocated(#[source] SafetensorsCheckpointError),
    #[error("the single-layer engine cannot be created")]
    EngineNotCreated(#[source] InferenceEngineError<CudaBackendError>),
    #[error("layer {layer_index} lies outside the decoder")]
    LayerOutsideTheDecoder { layer_index: usize },
    #[error("a cached single-layer backend state cannot be reloaded into the arena")]
    SingleLayerBackendNotReloaded(#[source] CudaBackendError),
    #[error(
        "the single-layer backend state names tensor {0}, which its layer's layout does not name"
    )]
    BackendStateTensorNameNotInLayerLayout(String),
    #[error(
        "the cached backend state names canonical tensor {0}, which the reloaded layer's layout canonicalization does not hold"
    )]
    CachedBackendStateCanonicalNameNotInLayoutCanonicalization(String),
    #[error("the rendered requests hold no prompt token")]
    NoStoreRows,
    #[error("the engine failed while a request was submitted")]
    EngineFailedOnSubmission(#[source] InferenceEngineError<CudaBackendError>),
    #[error("the engine does not submit request {request_index}")]
    RequestRejectedOnSubmission {
        request_index: usize,
        #[source]
        source: Box<InferenceEngineError<CudaBackendError>>,
    },
    #[error("the engine does not re-plan a request validated by another engine")]
    RequestNotReplanned(#[source] Box<InferenceEngineError<CudaBackendError>>),
    #[error("the engine does not validate request {request_index}")]
    RequestNotValidated {
        request_index: usize,
        #[source]
        source: Box<InferenceEngineError<CudaBackendError>>,
    },
    #[error("the arena the single-layer backends shared cannot be freed")]
    SingleLayerArenaNotFreed(#[source] CudaDriverError),
    #[error("the single-layer backend cannot be loaded")]
    SingleLayerBackendNotLoaded(#[source] CudaBackendError),
    #[error(
        "the single-layer capacity plan's KV page count is zero or exceeds 32-bit page indices"
    )]
    SingleLayerCacheCapacityNotDerived(#[source] CudaBackendError),
    #[error("the engine of a single-layer backend cannot be planned from its capacity plan")]
    SingleLayerEngineNotPlanned(#[source] Box<InferenceEngineError<CudaBackendError>>),
    #[error("the single-layer backend cannot be repurposed for a pass")]
    SingleLayerBackendNotRepurposed(#[source] CudaBackendError),
    #[error("the single-layer backend cannot be reserved")]
    SingleLayerBackendNotReserved(#[source] CudaBackendError),
    #[error("the capacity of the single-layer backend cannot be planned")]
    SingleLayerCapacityNotPlanned(#[source] CapacityPlanError),
    #[error("a single-layer engine step cannot be run")]
    StepNotRun(#[source] InferenceEngineError<CudaBackendError>),
    #[error("the device does not free the uploaded token ids")]
    TokenIdsNotFreed(#[source] CudaDriverError),
    #[error("the prompt token ids cannot be uploaded")]
    TokenIdsNotUploaded(#[source] CudaDriverError),
}
