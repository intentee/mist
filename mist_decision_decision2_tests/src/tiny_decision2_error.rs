use thiserror::Error;

use mist_decision_decision2::decision2_error::Decision2Error;
use mist_engine_driver_tests::tiny_engine_driver_error::TinyEngineDriverError;
use mist_safetensors_checkpoint_tests::written_shard_error::WrittenShardError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_document::tokenizer_document_error::TokenizerDocumentError;

#[derive(Debug, Error)]
pub enum TinyDecision2Error {
    #[error("the tiny Decision-2.0 model rejected the decision")]
    Decision2(#[source] Decision2Error),
    #[error("the tiny engine cannot be built")]
    EngineNotBuildable(#[source] TinyEngineDriverError),
    #[error("the synthetic head shard cannot be generated")]
    ShardNotGenerated(#[source] SyntheticSafetensorsShardError),
    #[error("the head shard cannot be written")]
    ShardNotWritten(#[source] WrittenShardError),
    #[error("the tokenizer fixture cannot be read")]
    TokenizerDocumentNotReadable(#[source] TokenizerDocumentError),
    #[error("the tiny tokenizer cannot be opened")]
    TokenizerNotOpenable(#[source] TokenizerError),
}
