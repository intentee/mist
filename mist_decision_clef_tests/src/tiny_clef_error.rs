use thiserror::Error;

use mist_decision_clef::clef_error::ClefError;
use mist_engine_thread_tests::tiny_engine_thread_error::TinyEngineThreadError;
use mist_readout_program_reference::reference_readout_program_error::ReferenceReadoutProgramError;
use mist_reference_model_qwen3_5::qwen3_5_reference_model_error::Qwen3_5ReferenceModelError;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard_error::WrittenShardError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_json::tokenizer_json_error::TokenizerJsonError;

#[derive(Debug, Error)]
pub enum TinyClefError {
    #[error("the tiny Clef backbone shard does not hold the tensors of its architecture")]
    BackboneNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the tiny Clef head shard does not hold the tensors of its layout")]
    HeadNotValidated(#[source] SafetensorsCheckpointError),
    #[error("the sizes of the tiny head's tensors do not fit in 64 bits")]
    HeadSchemaArithmeticOverflow,
    #[error("a tiny head tensor does not fit in memory")]
    HeadTensorSizeExceedsUsize(#[source] std::num::TryFromIntError),
    #[error("the tiny Clef model rejected its head, embeddings or markers")]
    Clef(#[source] ClefError),
    #[error("the tokens {start}..{end} lie outside the prompt")]
    DecodedSpanOutsideTokens { start: usize, end: usize },
    #[error("the tiny Clef engine cannot be built")]
    EngineNotBuildable(#[source] TinyEngineThreadError),
    #[error("the tiny Clef backbone cannot be loaded")]
    ModelNotLoadable(#[source] Qwen3_5ReferenceModelError),
    #[error("the tiny Clef readout program tensors cannot be read")]
    ReadoutProgramNotReadable(#[source] ReferenceReadoutProgramError),
    #[error("a tiny Clef shard cannot be generated")]
    ShardNotGenerated(#[source] SyntheticSafetensorsShardError),
    #[error("a tiny Clef shard cannot be written")]
    ShardNotWritten(#[source] WrittenShardError),
    #[error("a span of the prompt cannot be decoded")]
    SpanNotDecodable(#[source] TokenizerError),
    #[error("the tokenizer fixture cannot be read")]
    TokenizerJsonNotReadable(#[source] TokenizerJsonError),
    #[error("the tiny Clef tokenizer cannot be opened")]
    TokenizerNotOpenable(#[source] TokenizerError),
}
