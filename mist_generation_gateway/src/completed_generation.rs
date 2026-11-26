use mist_inference_engine::finish_reason::FinishReason;
use mist_inference_engine::generated_token::GeneratedToken;
use mist_inference_engine::generation_id::GenerationId;
use mist_token_constraint::grammar_capture::GrammarCapture;

use crate::validated_output::ValidatedOutput;

#[derive(Clone, Debug, PartialEq)]
pub struct CompletedGeneration {
    pub generation_id: GenerationId,
    pub generated_tokens: Vec<GeneratedToken>,
    pub grammar_captures: Vec<GrammarCapture>,
    pub finish_reason: FinishReason,
    pub validated_output: ValidatedOutput,
}
