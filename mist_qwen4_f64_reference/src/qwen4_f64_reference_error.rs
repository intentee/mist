use thiserror::Error;

use mist_qwen4_ngram_hash::qwen4_ngram_hash_error::Qwen4NgramHashError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;

/// Error returned when loading or evaluating the Qwen4 `f64` reference model.
#[derive(Debug, Error)]
pub enum Qwen4F64ReferenceError {
    #[error("checkpoint tensor `{name}` cannot be read")]
    CheckpointTensorUnreadable {
        name: String,
        #[source]
        source: Box<SafetensorsCheckpointError>,
    },
    #[error("invalid tensor `{name}`: {reason}")]
    InvalidTensor { name: String, reason: &'static str },
    #[error("PLE n-gram hash computation failed")]
    NgramHash(#[source] Qwen4NgramHashError),
    #[error("token id {token_id} exceeds vocabulary size {vocabulary_size}")]
    TokenOutOfVocabulary {
        token_id: u32,
        vocabulary_size: usize,
    },
}
