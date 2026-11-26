use mist_inference_engine::finish_reason::FinishReason;
use mist_inference_engine::generated_token::GeneratedToken;
use mist_inference_engine::generation_id::GenerationId;
use mist_token_constraint::grammar_capture::GrammarCapture;

use crate::validation_outcome::ValidationOutcome;

#[derive(Clone, Debug, PartialEq)]
pub struct CompletedGeneration {
    pub generation_id: GenerationId,
    pub generated_tokens: Vec<GeneratedToken>,
    pub grammar_captures: Vec<GrammarCapture>,
    pub finish_reason: FinishReason,
    pub validation_outcome: ValidationOutcome,
}
