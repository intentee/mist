use serde::Deserialize;

use crate::added_token::AddedToken;

#[derive(Debug, Deserialize)]
pub struct TokenizerJsonAddedTokens {
    pub added_tokens: Vec<AddedToken>,
}
