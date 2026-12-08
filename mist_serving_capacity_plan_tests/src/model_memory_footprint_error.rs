use thiserror::Error;

use mist_model_architecture::model_architecture_error::ModelArchitectureError;

#[derive(Debug, Error)]
pub enum ModelMemoryFootprintError {
    #[error("the architecture's decoder layout and tensor schemas cannot be derived")]
    DecoderLayoutAndTensorSchemasNotDerivable(#[source] ModelArchitectureError),
    #[error("the architecture's KV cache bytes per token cannot be derived")]
    KvCacheBytesPerTokenNotDerivable(#[source] ModelArchitectureError),
    #[error(
        "{bytes_per_token} KV cache bytes per token times {tokens_per_kv_page} tokens per page overflow u64"
    )]
    KvPageBytesPastU64 {
        bytes_per_token: u64,
        tokens_per_kv_page: u64,
    },
    #[error("the architecture's recurrent state bytes per sequence cannot be derived")]
    RecurrentStateBytesPerSequenceNotDerivable(#[source] ModelArchitectureError),
    #[error("the bytes of the architecture's consumed tensors overflow u64")]
    WeightBytesPastU64,
    #[error("a KV page of the architecture holds zero bytes")]
    ZeroByteKvPage,
}
