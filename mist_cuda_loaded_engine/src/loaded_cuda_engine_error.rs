use thiserror::Error;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_token_byte_table::token_byte_table_error::TokenByteTableError;

#[derive(Debug, Error)]
pub enum LoadedCudaEngineError {
    #[error("the CUDA backend's capacity cannot be planned in its reserved device memory")]
    BackendCapacityNotPlanned(#[source] CudaBackendError),
    #[error("the CUDA backend cannot reserve its device memory")]
    BackendMemoryNotReserved(#[source] CudaBackendError),
    #[error("the CUDA backend cannot load the model")]
    BackendNotLoadable(#[source] CudaBackendError),
    #[error("the KV cache capacity cannot be derived from the capacity plan")]
    CacheCapacityNotDerived(#[source] CudaBackendError),
    #[error("the model's embedding row count {row_count} does not fit usize")]
    EmbeddingRowCountExceedsUsize { row_count: u32 },
    #[error(
        "the step capacity of the CUDA backend cannot be derived from the model's declared context"
    )]
    StepCapacityNotDerived(#[source] CudaBackendError),
    #[error("the tokenizer does not give a token byte table for the model's logits")]
    TokenByteTableNotReadable(#[source] TokenByteTableError),
}
