use std::convert::Infallible;

use thiserror::Error;

use mist_backend::backend::Backend;
use mist_chat_output_splitter::chat_output_error::ChatOutputError;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;
use mist_decision_codec::decision_codec_error::DecisionCodecError;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_json_object_constraint::token_constraint_compiler_with_json_object_format_error::TokenConstraintCompilerWithJsonObjectFormatError;
use mist_token_byte_table::token_byte_table_error::TokenByteTableError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;
use mist_tokenizer::tokenizer_error::TokenizerError;

/// Failures while constructing an in-process `DecisionTestServer`.
#[derive(Debug, Error)]
pub enum DecisionTestServerError<TBackend: Backend<Error: 'static>> {
    #[error("chat output markers missing from tokenizer")]
    ChatOutputMarkers(#[source] ChatOutputError),
    #[error("decision option label table could not be created")]
    DecisionCodec(#[source] DecisionCodecError),
    #[error("engine could not be constructed")]
    Engine(#[source] InferenceEngineError<Infallible>),
    #[error("engine thread failed to start or become ready")]
    EngineThread(#[source] EngineThreadError<TBackend, LlguidanceTokenConstraintError>),
    #[error("grammar compiler could not be constructed")]
    GrammarCompiler(#[source] LlguidanceTokenConstraintError),
    #[error("JSON object constraint wrapper could not be constructed")]
    JsonObjectConstraint(
        #[source] TokenConstraintCompilerWithJsonObjectFormatError<LlguidanceTokenConstraintError>,
    ),
    #[error("token byte table could not be built")]
    TokenByteTable(#[source] TokenByteTableError),
    #[error("tokenizer failed to open or look up token")]
    Tokenizer(#[source] TokenizerError),
}
