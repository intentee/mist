use std::io;

use thiserror::Error;

use mist_decision_openjev::openjev_error::OpenJevError;
use mist_engine_driver_tests::tiny_engine_driver_error::TinyEngineDriverError;
use mist_tokenizer::tokenizer_error::TokenizerError;

#[derive(Debug, Error)]
pub enum TinyOpenJevError {
    #[error("the tiny OpenJev codec cannot be built")]
    CodecNotBuildable(#[source] OpenJevError),
    #[error("the tiny OpenJev engine cannot be built")]
    EngineNotBuildable(#[source] TinyEngineDriverError),
    #[error("the byte-level tokenizer fixture cannot be parsed")]
    TokenizerFixtureNotParsable(#[source] serde_json::Error),
    #[error("the byte-level tokenizer fixture cannot be read")]
    TokenizerFixtureNotReadable(#[source] io::Error),
    #[error("the normalized tokenizer cannot be written")]
    TokenizerNotWritable(#[source] io::Error),
    #[error("the tokenizer cannot be opened")]
    TokenizerNotOpenable(#[source] TokenizerError),
}
