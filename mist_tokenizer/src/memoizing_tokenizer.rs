use std::collections::HashMap;

use crate::model_tokenizer::ModelTokenizer;
use crate::tokenizer_error::TokenizerError;

pub struct MemoizingTokenizer<'tokenizer> {
    tokenizer: &'tokenizer ModelTokenizer,
    encoded_texts: HashMap<String, Vec<u32>>,
    found_token_ids: HashMap<String, Option<u32>>,
}

impl<'tokenizer> MemoizingTokenizer<'tokenizer> {
    #[must_use]
    pub fn new(tokenizer: &'tokenizer ModelTokenizer) -> Self {
        Self {
            tokenizer,
            encoded_texts: HashMap::new(),
            found_token_ids: HashMap::new(),
        }
    }

    /// # Errors
    ///
    /// Returns the [`TokenizerError`] of a text the tokenizer cannot encode.
    pub fn encode(&mut self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        match self.encoded_texts.get(text) {
            Some(token_ids) => Ok(token_ids.clone()),
            None => self.tokenizer.encode(text).inspect(|token_ids| {
                self.encoded_texts
                    .insert(text.to_owned(), token_ids.clone());
            }),
        }
    }

    pub fn find_token_id(&mut self, token: &str) -> Option<u32> {
        self.found_token_ids.get(token).copied().unwrap_or_else(|| {
            let found_token_id = self.tokenizer.find_token_id(token);

            self.found_token_ids
                .insert(token.to_owned(), found_token_id);

            found_token_id
        })
    }

    /// # Errors
    ///
    /// Returns [`TokenizerError::TokenStringNotInVocabulary`] when the token is not exactly one vocabulary entry.
    pub fn token_id(&mut self, token: &str) -> Result<u32, TokenizerError> {
        self.find_token_id(token)
            .ok_or_else(|| TokenizerError::TokenStringNotInVocabulary {
                token: token.to_owned(),
            })
    }
}

#[cfg(test)]
mod tests {
    use mist_token_byte_table_tests::tiny_tokenizer_path::tiny_tokenizer_path;

    use super::MemoizingTokenizer;
    use crate::opened_tokenizer::OpenedTokenizer;
    use crate::tokenizer_error::TokenizerError;

    #[test]
    fn memoized_encoding_of_repeated_text_matches_the_tokenizer() {
        let tokenizer = OpenedTokenizer::open(&tiny_tokenizer_path())
            .unwrap()
            .model_tokenizer;
        let mut memoizing_tokenizer = MemoizingTokenizer::new(&tokenizer);
        let expected = tokenizer.encode("ab").unwrap();

        assert_eq!(
            [
                memoizing_tokenizer.encode("ab").unwrap(),
                memoizing_tokenizer.encode("ab").unwrap()
            ],
            [expected.clone(), expected]
        );
    }

    #[test]
    fn memoized_token_id_of_a_repeated_token_matches_the_tokenizer() {
        let tokenizer = OpenedTokenizer::open(&tiny_tokenizer_path())
            .unwrap()
            .model_tokenizer;
        let mut memoizing_tokenizer = MemoizingTokenizer::new(&tokenizer);
        let expected = tokenizer.token_id("<|im_end|>").unwrap();

        assert_eq!(
            [
                memoizing_tokenizer.token_id("<|im_end|>").unwrap(),
                memoizing_tokenizer.token_id("<|im_end|>").unwrap()
            ],
            [expected, expected]
        );
    }

    #[test]
    fn memoizing_tokenizer_finds_no_id_for_a_token_absent_from_the_vocabulary() {
        let tokenizer = OpenedTokenizer::open(&tiny_tokenizer_path())
            .unwrap()
            .model_tokenizer;

        assert!(matches!(
            MemoizingTokenizer::new(&tokenizer).token_id("<|not a token|>"),
            Err(TokenizerError::TokenStringNotInVocabulary { .. })
        ));
    }
}
