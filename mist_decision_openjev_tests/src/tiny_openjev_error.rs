use thiserror::Error;

use mist_decision_openjev::openjev_error::OpenJevError;
use mist_engine_thread_tests::tiny_engine_thread_error::TinyEngineThreadError;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tokenizer_json_file::tokenizer_json_error::TokenizerJsonError;

#[derive(Debug, Error)]
pub enum TinyOpenJevError {
    #[error("the tiny OpenJev codec cannot be built")]
    CodecNotBuildable(#[source] OpenJevError),
    #[error("the tiny OpenJev engine cannot be built")]
    EngineNotBuildable(#[source] TinyEngineThreadError),
    #[error("the byte-level tokenizer fixture is not a JSON object")]
    TokenizerFixtureNotAnObject,
    #[error("the byte-level tokenizer fixture cannot be read")]
    TokenizerFixtureNotReadable(#[source] TokenizerJsonError),
    #[error("the tokenizer cannot be opened")]
    TokenizerNotOpenable(#[source] TokenizerError),
}
