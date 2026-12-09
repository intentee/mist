use mist_continuous_batching_engine::generated_token::GeneratedToken;
use mist_continuous_batching_engine::generation_ending::GenerationEnding;
use mist_continuous_batching_engine::generation_id::GenerationId;
use mist_token_constraint::grammar_capture::GrammarCapture;

use crate::validation_outcome::ValidationOutcome;

#[derive(Clone, Debug, PartialEq)]
pub struct CompletedGeneration {
    pub generation_id: GenerationId,
    pub output_tokens: Vec<GeneratedToken>,
    pub grammar_captures: Vec<GrammarCapture>,
    pub ending: GenerationEnding,
    pub validation_outcome: ValidationOutcome,
}

impl CompletedGeneration {
    #[must_use]
    pub const fn generated_token_count(&self) -> usize {
        match self.ending {
            GenerationEnding::MaxGeneratedTokenCountReached => self.output_tokens.len(),
            GenerationEnding::StopTokenGenerated { .. } => {
                self.output_tokens.len().saturating_add(1)
            }
        }
    }
}
