use std::collections::BTreeMap;
use std::sync::Arc;

use mist_tokenizer::memoizing_tokenizer::MemoizingTokenizer;
use mist_tokenizer::tokenizer_error::TokenizerError;

use crate::chat_prompt_error::ChatPromptError;

#[derive(Clone, Debug)]
pub struct FixedTextTokenIds {
    encodings_of_fixed_texts: BTreeMap<&'static str, Result<Vec<u32>, Arc<TokenizerError>>>,
}

impl FixedTextTokenIds {
    #[must_use]
    pub fn new(fixed_texts: &[&'static str], tokenizer: &mut MemoizingTokenizer) -> Self {
        Self {
            encodings_of_fixed_texts: fixed_texts.iter().fold(
                BTreeMap::new(),
                |mut encodings_of_fixed_texts, &fixed_text| {
                    encodings_of_fixed_texts
                        .insert(fixed_text, tokenizer.encode(fixed_text).map_err(Arc::new));

                    encodings_of_fixed_texts
                },
            ),
        }
    }

    /// # Errors
    ///
    /// Returns [`ChatPromptError::FixedTextNotTokenizable`] when the tokenizer could not encode the text, or [`ChatPromptError::FixedTextNotEncodedAtStartup`] when it is not one of the fixed texts this table was built from.
    pub fn token_ids_of(&self, fixed_text: &'static str) -> Result<&[u32], ChatPromptError> {
        self.encodings_of_fixed_texts
            .get(fixed_text)
            .ok_or(ChatPromptError::FixedTextNotEncodedAtStartup { fixed_text })
            .and_then(|encoding| {
                encoding
                    .as_deref()
                    .map_err(Arc::clone)
                    .map_err(ChatPromptError::FixedTextNotTokenizable)
            })
    }
}
