use mist_token_constraint::grammar_capture::GrammarCapture;

use crate::generated_token::GeneratedToken;

#[derive(Clone, Debug, PartialEq)]
pub enum TokenGeneration {
    Output {
        generated_token: GeneratedToken,
        completed_grammar_captures: Vec<GrammarCapture>,
    },
    Stop {
        generated_token: GeneratedToken,
    },
}

impl TokenGeneration {
    #[must_use]
    pub const fn generated_token(&self) -> &GeneratedToken {
        match self {
            Self::Output {
                generated_token, ..
            }
            | Self::Stop { generated_token } => generated_token,
        }
    }
}
