use thiserror::Error;

use mist_decision_kev::kev_error::KevError;
use mist_engine_driver_tests::tiny_engine_driver_error::TinyEngineDriverError;
use mist_reference_model_qwen3_5::qwen3_5_reference_model_error::Qwen3_5ReferenceModelError;
use mist_safetensors_checkpoint_tests::written_shard_error::WrittenShardError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_document::tokenizer_document_error::TokenizerDocumentError;
use mist_torch_checkpoint_tests::torch_archive_fixture_error::TorchArchiveFixtureError;

#[derive(Debug, Error)]
pub enum TinyKevError {
    #[error("the tiny Kev engine cannot be built")]
    EngineNotBuildable(#[source] TinyEngineDriverError),
    #[error("the tiny Kev head cannot be written")]
    HeadNotWritten(#[source] TorchArchiveFixtureError),
    #[error("the tiny Kev model rejected the decision")]
    Kev(#[source] KevError),
    #[error("the tiny Kev model cannot be loaded")]
    ModelNotLoadable(#[source] Qwen3_5ReferenceModelError),
    #[error("a tiny Kev shard cannot be generated")]
    ShardNotGenerated(#[source] SyntheticSafetensorsShardError),
    #[error("a tiny Kev shard cannot be written")]
    ShardNotWritten(#[source] WrittenShardError),
    #[error("the tokenizer fixture cannot be read")]
    TokenizerDocumentNotReadable(#[source] TokenizerDocumentError),
    #[error("the tiny Kev tokenizer cannot be opened")]
    TokenizerNotOpenable(#[source] TokenizerError),
}
