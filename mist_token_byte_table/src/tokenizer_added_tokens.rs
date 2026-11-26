use serde::Deserialize;

use crate::added_token::AddedToken;

#[derive(Debug, Deserialize)]
pub struct TokenizerAddedTokens {
    pub added_tokens: Vec<AddedToken>,
}
