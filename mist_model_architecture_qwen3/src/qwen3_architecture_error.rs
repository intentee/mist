use thiserror::Error;

use mist_decoder_layout::decoder_layout_error::DecoderLayoutError;

#[derive(Debug, Error)]
pub enum Qwen3ArchitectureError {
    #[error("the decoder layout cannot be derived")]
    DecoderLayoutNotDerivable(#[source] DecoderLayoutError),
    #[error("the KV cache bytes per token overflow u64")]
    KvCacheBytesPerTokenPastU64,
    #[error("the KV cache elements per token overflow u64")]
    KvCacheElementsPerTokenPastU64,
    #[error("the layer count overflows u64")]
    LayerCountPastU64,
}
