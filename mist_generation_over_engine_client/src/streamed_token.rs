use mist_continuous_batching_engine::generated_token::GeneratedToken;
use mist_incremental_text_decoder::decoded_token::DecodedToken;
use mist_token_constraint::grammar_capture::GrammarCapture;

#[derive(Clone, Debug, PartialEq)]
pub struct StreamedToken {
    pub generated_token: GeneratedToken,
    pub decoded_token: DecodedToken,
    pub completed_grammar_captures: Vec<GrammarCapture>,
}
