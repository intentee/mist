use mist_token_constraint::grammar_capture::GrammarCapture;

use crate::generated_token::GeneratedToken;

#[derive(Clone, Debug, PartialEq)]
pub struct TokenGeneration {
    pub generated_token: GeneratedToken,
    pub completed_grammar_captures: Vec<GrammarCapture>,
}
